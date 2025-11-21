# 学习率初始化与调度（base_train 与 mid_train）

## 总览
- 模型将参数分为三组并分别设置初始学习率：
  - `embedding`（词嵌入，AdamW）
  - `lm_head`（输出头，AdamW）
  - `matrix`（Transformer 线性层矩阵MHA与MLP层，Muon）
- AdamW 组的学习率随模型宽度按 `1/√dmodel` 缩放；Muon 组使用固定学习率。
- 训练过程中，当前学习率统一由 `current_lr = initial_lr * lr_multiplier` 决定，`initial_lr` 在优化器创建时保存。

## 初始化位置与数值
- 代码入口：`nanochat/gpt.py:setup_optimizers`
  - 维度缩放系数：
    - `dmodel_lr_scale = (n_embd / 768) ** -0.5 = 1 / sqrt(n_embd / 768)`
  - 初始学习率（保存到每个参数组的 `group["initial_lr"]`）：
    - `lm_head.initial_lr = unembedding_lr * dmodel_lr_scale`（默认 `unembedding_lr = 0.004`）
    - `embedding.initial_lr = embedding_lr * dmodel_lr_scale`（默认 `embedding_lr = 0.2`）
    - `matrix.initial_lr = matrix_lr`（默认 `matrix_lr = 0.02`，不随维度缩放）

## 预训练（scripts/base_train.py）调度
- 调度函数：`get_lr_multiplier(it)`（按迭代步 `it` 分段）
  - 配置参数：`warmup_ratio`、`warmdown_ratio`、`final_lr_frac`
  - 公式（线性分段）：
    - 预热段：`it < warmup_iters`，`lrm = (it + 1) / warmup_iters`
    - 平台段：`warmup_iters ≤ it ≤ num_iterations - warmdown_iters`，`lrm = 1.0`
    - 收尾段：`it > num_iterations - warmdown_iters`，
      - `progress = (num_iterations - it) / warmdown_iters`
      - `lrm = progress * 1.0 + (1 - progress) * final_lr_frac`
- 应用位置：每步更新前，对所有优化器参数组：
  - `group["lr"] = group["initial_lr"] * lrm`
- 默认配置（可通过 CLI 覆盖）：
  - `warmup_ratio = 0.0`（默认无预热）
  - `warmdown_ratio = 0.2`（最后 20% 线性衰减）
  - `final_lr_frac = 0.0`（衰减到 0）
- 相关：Muon 动量随步数线性上调（见下文）。

## Midtrain（scripts/mid_train.py）调度
- 初始整体缩放：在优化器创建后，先将每组 LR 乘以 `init_lr_frac`（默认 `1.0`），并将乘后的值写回 `initial_lr`：
  - `group["lr"] = group["lr"] * init_lr_frac`
  - `group["initial_lr"] = group["lr"]`
- 调度函数：`get_lr_multiplier(progress)`（按训练进度 `progress∈[0,1]`）
  - 前 80%：`lrm = 1.0`
  - 后 20%：线性降到 0，`lrm = 1 - (progress - 0.8) / 0.2`
- 进度来源：
  - 若设定了 `num_iterations > 0`：`progress = it / num_iterations`
  - 否则近似使用数据游标比率：`progress = cursor / dataset_size`
  - 每微步保持单调：`progress = max(progress, approx_progress)`
- 应用位置：每步更新前，对所有优化器参数组：
  - `group["lr"] = group["initial_lr"] * lrm`

## Muon 动量调度（两脚本一致）
- 函数：`get_muon_momentum(it)`
  - `frac = min(it / 300, 1)`，`momentum = (1 - frac) * 0.85 + frac * 0.95`
  - 含义：前 300 步线性上调动量，从 `0.85 → 0.95`，之后保持 `0.95`。
- 应用：每步对 Muon 优化器的参数组写入 `group["momentum"] = momentum`。

## 示例计算
- 以 `base_train` 默认 `depth = 20 → n_embd = depth * 64 = 1280` 为例：
  - `dmodel_lr_scale = 1 / sqrt(1280 / 768) ≈ 0.775`
  - `lm_head.initial_lr ≈ 0.004 * 0.775 ≈ 0.0031`
  - `embedding.initial_lr ≈ 0.2 * 0.775 ≈ 0.155`
  - `matrix.initial_lr = 0.02`
- 如在 `mid_train` 设置 `init_lr_frac = 0.5`：上述三组 `initial_lr` 会在 midtrain 启动时整体再乘以 `0.5`，随后按进度进行后 20% 的线性衰减。

## 注意事项与建议
- `initial_lr` 是调度基准，训练中的实际 LR 始终为 `initial_lr * lrm`；不要直接修改 `group["lr"]` 而忘记更新/使用 `initial_lr`。
- AdamW 组随 `dmodel` 缩放，Muon 不缩放；如显著增宽模型，适当关注 `embedding_lr`/`unembedding_lr` 的有效步长。
- `base_train` 的调度更灵活（支持预热与非零终值），`mid_train` 更简洁（仅在最后 20% 线性收敛）。如需要在 midtrain 引入预热，可复用 `base_train` 的分段逻辑。
- Muon 的动量上调与 LR 衰减配合使用，通常能带来更稳的收敛；如早期不稳，可降低 `init_lr_frac` 或提高 `warmdown_ratio`。
- 若改为权重绑定（`lm_head` 与 `wte` tie weights），需重新审视 `unembedding_lr` 与初始化策略；当前实现是 untied。

## 代码参考位置
- 优化器初始化与分组：`nanochat/gpt.py:setup_optimizers`
- 预训练 LR 调度：`scripts/base_train.py:get_lr_multiplier`
- Midtrain LR 调度：`scripts/mid_train.py:get_lr_multiplier`
- Muon 动量调度：`scripts/base_train.py:get_muon_momentum`、`scripts/mid_train.py:get_muon_momentum`
