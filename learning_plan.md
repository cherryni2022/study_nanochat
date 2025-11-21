# LLM 全流程学习计划（nanochat）

> 目标：系统掌握从数据→分词→预训练→中期训练→SFT→RL→评测→推理/部署的完整流程，并能在本仓库上独立跑通小规模演示与读懂关键源码。

## 学习节奏与时间轴
- 快速路线（2–3 周，每天 1–2 小时）：模块 0–5 + WebUI，评测覆盖 ARC/GSM8K 二选一。
- 深入路线（4–6 周，每天 2–3 小时）：完整模块 0–9，评测覆盖 ARC/GSM8K/MMLU/HumanEval，并总结报告。
- 每个模块按“概念 → 读源码 → 动手跑 → 指标记录 → 总结”的闭环推进。

## 环境准备（Mac：CPU/MPS）
- 必备：`xcode-select --install`、Python `>=3.10`、Rust 工具链。
- 依赖与虚拟环境（项目根目录）：
  - 安装 uv：`curl -LsSf https://astral.sh/uv/install.sh | sh`
  - 创建与同步：`uv venv && uv sync --extra cpu && source .venv/bin/activate`
  - 安装 Rust：`curl -sSf https://sh.rustup.rs | sh -s -- -y && source $HOME/.cargo/env`
  - 编译 Python 扩展（rustbpe）：`uv run maturin develop --release --manifest-path rustbpe/Cargo.toml`

---

## 模块 0｜必备基础
- 概念：Transformer（多头注意力、残差、归一化、RoPE）、优化器（AdamW/Muon）、分布式与梯度累积、采样（温度、top‑k）。
- 阅读建议：Attention Is All You Need、RoPE 相关论文/博客、AdamW 实践、采样策略综述。
- 产出：用 1 页笔记解释一次前向/反向、RoPE 作用、为何使用梯度累积。

## 模块 1｜数据与分词
- 关键代码：`nanochat/dataset.py`、`nanochat/dataloader.py`、`nanochat/tokenizer.py`、`rustbpe/src/lib.rs`
- 要点：
  - BPE 训练核心（对频统计、堆更新、非重叠合并）；GPT‑4 风格预分词正则。
  - RustBPE 暴露接口：`train_from_iterator`、`get_mergeable_ranks`、`encode`；推理侧用 `tiktoken`。
  - 特殊标记：`<|bos|>`、`<|user_start|>`、`<|assistant_start|>` 等在对话渲染中的角色。
- 动手：
  - 构建环境并编译 rustbpe （ maturin develop --release --manifest-path rustbpe/Cargo.toml）
  - 预训练数据示例：`python -m nanochat.dataset -n 4`
  - 训练分词器：`python -m scripts.tok_train --max_chars=1000000000`
  - 压缩率评估：`python -m scripts.tok_eval`
- 验收：检查 `~/.cache/nanochat/tokenizer/tokenizer.pkl` 与 `token_bytes.pt`，以及 `vocab_size` 与模型配置一致。

## 模块 2｜模型架构
- 关键代码：`nanochat/gpt.py`、`nanochat/common.py`、`nanochat/configurator.py`
- 要点：
  - `GPTConfig` 字段（深度/宽度/头数/`vocab_size`）与前向路径张量形状。
  - RoPE 注入与 KV Cache；设备与精度初始化（`autodetect_device_type`、`compute_init`）。
- 动手：画出一次前向的形状流；将 `depth` 改小/改大，观察内存/吞吐变化。
- 验收：能逐层说明输入/输出形状与 RoPE 的注入点。

## 模块 3｜基础预训练（Base）
- 关键：`scripts/base_train.py`、`scripts/base_eval.py`、`scripts/base_loss.py`、`nanochat/adamw.py`、`nanochat/muon.py`、`nanochat/checkpoint_manager.py`
- 要点：设备/总 batch、梯度累积；bpb（bits‑per‑byte）与损失关系；CORE 指标评测；断点保存与加载。
- 动手（CPU/MPS 小规模示例）：
  - 训练：
    ```bash
    python -m scripts.base_train \
      --depth=4 \
      --max_seq_len=1024 \
      --device_batch_size=1 \
      --total_batch_size=1024 \
      --eval_every=50 \
      --eval_tokens=4096 \
      --core_metric_every=50 \
      --core_metric_max_per_task=12 \
      --sample_every=50 \
      --num_iterations=50
    ```
  - 损失评估：`python -m scripts.base_loss --device_batch_size=1 --split_tokens=4096`
  - CORE 评测：`python -m scripts.base_eval --max-per-task=16`
- 验收：`~/.cache/nanochat/base_checkpoints` 下生成权重，记录 bpb/CORE。

## 模块 4｜中期训练（Mid）
- 关键：`scripts/mid_train.py`、`scripts/chat_eval.py`、`nanochat/report.py`、`tasks/`
- 要点：能力迁移/指令化；评测任务集与指标；可混入合成身份（`dev/gen_synthetic_data.py`）。
- 动手：
  - 训练：
    ```bash
    python -m scripts.mid_train \
      --max_seq_len=1024 \
      --device_batch_size=1 \
      --eval_every=50 \
      --eval_tokens=4096 \
      --total_batch_size=1024 \
      --num_iterations=100
    ```
  - 评测（示例）：`python -m scripts.chat_eval --source=mid --max-new-tokens=128 --max-problems=20`
- 验收：`~/.cache/nanochat/mid_checkpoints` 下生成权重；任务精度相较 Base 有提升。

## 模块 5｜监督微调（SFT）
- 关键：`scripts/chat_sft.py`、`nanochat/tokenizer.py`（`render_conversation`）
- 要点：对话渲染协议（哪些 token 被监督）；采样设置（生成长度、温度、top‑k）。
- 动手：
  ```bash
  python -m scripts.chat_sft \
    --device_batch_size=1 \
    --target_examples_per_step=4 \
    --num_iterations=100 \
    --eval_steps=4 \
    --eval_metrics_max_problems=16
  ```
- 验收：`~/.cache/nanochat/chatsft_checkpoints` 存在；CLI/WebUI 对话质量明显改善。

## 模块 6｜强化学习（RL）
- 关键：`scripts/chat_rl.py`、`nanochat/execution.py`
- 要点：完成式渲染（`render_for_completion`）；奖励设计；工具调用片段（`<|python_start|>` 等）的训练与评测路径。
- 动手：跑通最小步数 RL（验证代码路径），记录与 SFT 的差异。
- 验收：理解 RL 接入点与 reward 影响；能解释工具调用的 token 协议。

## 模块 7｜推理引擎与服务
- 关键：`nanochat/engine.py`、`scripts/chat_web.py`、`nanochat/ui.html`
- 要点：KV Cache、批量化、流式输出；采样参数与约束；WorkerPool 复用；设备类型（`cuda|mps|cpu`）；防滥用限值。
- 动手：
  - 启动 Web 服务：`python -m scripts.chat_web --device-type=mps --port=8000`
  - 浏览器访问 `http://localhost:8000/`；调用 `/health`、`/stats` 观察状态与 GPU/MPS 利用率。
- 验收：本机可对话；能解释请求如何路由到 worker、以及流式输出机制。

## 模块 8｜评测与报告
- 关键：`nanochat/core_eval.py`、`scripts/chat_eval.py`、`tasks/*.py`、`nanochat/report.py`
- 要点：任务加载与指标计算；`report.md` 的生成逻辑与摘要表解读。
- 动手：选择 ARC/GSM8K/MMLU 等至少 2 项评测；`python -m nanochat.report generate` 生成报告。
- 验收：报告包含完整表格与摘要，解释各数值含义与训练阶段影响。

## 模块 9｜工程与扩展
- 要点：断点管理与恢复；分词器/模型版本兼容；超参对内存/速度影响；RustBPE 的性能路径（并行计数、堆、热循环避免 HashMap）。
- 动手：修改预分词正则或 BPE 训练参数，观察对分词与 bpb 的影响；用 `tasks/customjson.py` 自定义评测集。
- 验收：写出改动前后数据与指标对比，形成工程化洞见。

---

## 里程碑
1) 分词器训练与评估完成，记录压缩率与样例切分（含特殊标记）。
2) Base 训练与 CORE/bpb 指标记录，理解梯度累积与吞吐权衡。
3) Mid/SFT 最小跑通，WebUI 对话演示，写出行为对比与采样参数影响。
4) 评测任务与报告生成，汇总各阶段指标与观察。
5) （选做）RL 与工具调用路径，说明奖励设计与训练差异。

## 指标与观测清单
- 训练：bpb 轨迹、吞吐（tokens/s）、显存/内存占用、梯度累积步数与总 batch。
- 评测：CORE、ARC/GSM8K/MMLU/HumanEval 的分数与样例；ChatCORE（若启用）。
- 推理：平均生成速率、首 token 延迟、温度与 top‑k 对输出质量影响。
- 产物位置：`~/.cache/nanochat/{base|mid|chatsft|chatrl}_checkpoints`、`~/.cache/nanochat/tokenizer/`。

## 常见问题（Mac）
- `rustbpe` 编译失败：安装/加载 Rust（`rustup`、`source ~/.cargo/env`），再 `maturin develop`。
- MPS 不可用：确认 `import torch; torch.backends.mps.is_available()`；必要时更新 `torch>=2.8.0` 并使用 `uv sync --extra cpu`。
- 显存/内存不足：降低 `--device_batch_size`、`--num_iterations`、`--max_seq_len`；依赖梯度累积补偿吞吐。
- WebUI 找不到模型：先跑完 Base→Mid→SFT（或指定 `--source`、`--model-tag`、`--step`）。

## 笔记模板（建议）
- 模块名称：
- 目标与关键概念：
- 阅读函数/文件：
- 运行命令与参数：
- 指标与观测（bpb/CORE/任务精度/吞吐）：
- 问题与解答：
- 复盘与下一步：

## 下一步
- 若你走快速路线：按顺序完成模块 0–5，并启动 `python -m scripts.chat_web --device-type=mps --port=8000` 与模型对话。
- 若你走深入路线：覆盖模块 6–9，并在 `report.md` 中形成阶段性总结。
- 需要日程化（按天/按周）拆分，请告知你的时间预算与偏好，我将生成更细化的每日计划。