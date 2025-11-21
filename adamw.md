# DistAdamW 实现逻辑与通信示例

本文详细总结 `nanochat/adamw.py` 中分布式优化器 `DistAdamW` 的实现逻辑，并附上 `reduce_scatter_tensor` 在 `world_size=2` 的数值示例，帮助理解其在 ZeRO-2 风格下的“梯度归约+分片、状态分片、参数回拼”的训练链路。

## 设计背景与目标
- 分布式场景中，完整的梯度与优化器状态会成为内存与带宽的瓶颈。
- ZeRO-2 思路：
  - 使用 `reduce_scatter` 获得“平均梯度的分片”，每个 rank 仅保有自己负责的一段梯度；
  - 优化器状态（`exp_avg`/`exp_avg_sq`）也按分片维护，避免在每个 rank 上维护全量状态；
  - 对参数的分片进行本地更新后，用 `all_gather_into_tensor` 将各分片回拼为完整参数副本，以保持每个进程的权重一致。

## 代码结构总览
文件：`nanochat/adamw.py`

- 类定义：`class DistAdamW(torch.optim.Optimizer)`
- 关键方法：`step()`（带 `@torch.compile` 与 `@torch.no_grad`）
- 核心通信：
  - `dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True)`
  - `dist.all_gather_into_tensor(p, p_slice, async_op=True)`

## 参数与状态的分片假设
- 约束：参数与其梯度都按第 0 维进行均匀切分，且 `shape[0] % world_size == 0`。
- 术语：
  - `rank_size = shape[0] // world_size` 为每个进程负责的行数（分片大小）。
  - `p_slice = p[rank * rank_size : (rank + 1) * rank_size]` 为当前进程的参数分片。
  - `grad_slice` 与 `p_slice` 形状相同，表示当前进程负责的“平均梯度分片”。

## step() 方法的执行流程
1. 通信准备与分片梯度的获取
   - 获取 `rank` 与 `world_size`。
   - 遍历参数组与参数，计算 `rank_size`；分配 `grad_slice` 的输出缓冲：`torch.empty_like(grad[:rank_size])`。
   - 调用 `reduce_scatter_tensor`：
     - 输入是该进程的完整梯度 `grad`（与其他进程同形状）；
     - 输出是当前进程的“自己负责分段”的平均梯度 `grad_slice`；
     - 使用 `op=AVG`，即在所有进程的同段梯度上做逐元素平均；
     - 异步通信，记录 `Future`，后续按需 `.wait()` 实现计算与通信的重叠。

2. 初始化或读取优化器状态（按分片）
   - 每个参数分片维护状态字典 `state[p]`：
     - `step`：步数（int64 张量）；
     - `exp_avg`：一阶动量（形状与 `p_slice` 一致）；
     - `exp_avg_sq`：二阶动量（形状与 `p_slice` 一致）。
   - 若状态不存在，按分片形状初始化为零。

3. 解耦权重衰减（Decoupled Weight Decay）
   - 如果 `wd != 0`，执行：`p_slice.mul_(1 - lr * wd * getattr(p, "wd_mul", 1.0))`
   - 这一步直接对权重分片缩放，不参与动量计算，体现 AdamW 的“解耦”思想。

4. 动量更新与偏置校正
   - 读取 `beta1, beta2, eps, lr`（支持参数上的 `lr_mul`）与 `g_slice`（平均梯度分片）。
   - 更新动量：
     - `exp_avg.mul_(beta1).add_(g_slice, alpha=1 - beta1)`
     - `exp_avg_sq.mul_(beta2).addcmul_(g_slice, g_slice, value=1 - beta2)`
   - 偏置校正：
     - `bias1 = 1 - beta1 ** t`
     - `bias2 = 1 - beta2 ** t`

5. 计算更新量并应用到参数分片
   - `denom = exp_avg_sq.sqrt().add_(eps)`
   - `step_size = lr * (torch.sqrt(bias2) / bias1)`
   - `update = exp_avg.div(denom).mul_(step_size)`
   - `p_slice.add_(other=update, alpha=-1.0)`（就地更新分片参数）

6. 参数回拼（All-Gather）
   - 对每个参数分片，调用 `all_gather_into_tensor(p, p_slice, async_op=True)`：
     - 将各 rank 的 `p_slice` 回拼到完整 `p`；
     - 每个进程最终都持有一致的完整权重副本。
   - 收集所有 `Future`，统一 `wait()`，保证参数已完成回拼。

## 通信与并行设计要点
- `reduce_scatter_tensor(..., op=AVG)`：一次通信完成梯度的归约与分片，比“先 `all_reduce` 再切分”更高效。
- 异步通信：通过 `.get_future()` 与延迟 `.wait()`，让通信与计算重叠，提升吞吐。
- 状态分片：动量与二阶动量只维护与 `p_slice` 等形的分片，降低内存压力。
- 参数回拼：每步结束用 `all_gather_into_tensor` 保证所有进程权重一致，便于后续前向与梯度计算。

## reduce_scatter_tensor 示例（world_size=2）
- 设 `world_size=2`，两个进程：`rank=0` 与 `rank=1`。
- 某梯度 `grad` 形状为 `6×4`，按第 0 维均匀切分：每段 3 行（`rank_size=3`）。
- 每个进程输入：
  - `rank0` 本地 `grad`（示意）：
    - 行0: `[1, 1, 1, 1]`
    - 行1: `[2, 2, 2, 2]`
    - 行2: `[3, 3, 3, 3]`
    - 行3: `[4, 4, 4, 4]`
    - 行4: `[5, 5, 5, 5]`
    - 行5: `[6, 6, 6, 6]`
  - `rank1` 本地 `grad`：
    - 行0: `[10, 10, 10, 10]`
    - 行1: `[20, 20, 20, 20]`
    - 行2: `[30, 30, 30, 30]`
    - 行3: `[40, 40, 40, 40]`
    - 行4: `[50, 50, 50, 50]`
    - 行5: `[60, 60, 60, 60]`
- `reduce_scatter_tensor(..., op=AVG)` 的工作：
  - 将 6 行切为两段：段0（行0..2），段1（行3..5）。
  - 做逐元素平均并“分发”到相应进程的 `grad_slice`：
    - `rank0` 获得段0平均：
      - 行0: `([1,1,1,1] + [10,10,10,10]) / 2 = [5.5, 5.5, 5.5, 5.5]`
      - 行1: `([2,2,2,2] + [20,20,20,20]) / 2 = [11, 11, 11, 11]`
      - 行2: `([3,3,3,3] + [30,30,30,30]) / 2 = [16.5, 16.5, 16.5, 16.5]`
    - `rank1` 获得段1平均：
      - 行3: `([4,4,4,4] + [40,40,40,40]) / 2 = [22, 22, 22, 22]`
      - 行4: `([5,5,5,5] + [50,50,50,50]) / 2 = [27.5, 27.5, 27.5, 27.5]`
      - 行5: `([6,6,6,6] + [60,60,60,60]) / 2 = [33, 33, 33, 33]`
- 随后每个进程用自己的 `grad_slice` 更新对应的 `p_slice`（参数分片），最后用 `all_gather_into_tensor(p, p_slice)` 将两段分片回拼为完整参数 `p`。

## 与 all_reduce 的关系
- `reduce_scatter(AVG)` 等效于 `all_reduce(AVG)` + “按第 0 维切片并分发”，但以一次通信完成，带宽与延迟更优。
- 在 ZeRO-2 中，先拿到“平均梯度分片”，只用分片状态进行优化，再回拼参数；能显著降低内存占用。

## 关键注意事项与常见坑
- 维度整除：确保 `grad.shape[0] % world_size == 0`，否则通信接口会报错。
- 参与一致：所有进程必须在同一参数、同一时刻参与通信，且 `grad`/`grad_slice` 形状、dtype、设备一致。
- 平均已包含除以 `world_size`：`op=AVG` 已完成平均，不要重复除。
- 异步语义：使用 `.get_future()` 并在需要处 `.wait()`，注意不要提前使用未完成的张量。
- 参数分片与梯度分片一致性：`p_slice` 与 `grad_slice` 必须对齐同一维度与大小。

## 在 nanochat 中的使用位置与流程
- `DistAdamW.step()`：如上所述，完成分片梯度获取→状态更新→分片参数更新→参数回拼。
- 其余模块：`gpt.py` 中的优化器分组会为不同类型参数选择对应优化器（例如矩阵权重一般走 `DistAdamW`），并提供学习率/权重衰减倍乘因子（`lr_mul`、`wd_mul`）。

## 小结
- `DistAdamW` 将 AdamW 的核心更新（动量、一二阶、偏置校正、解耦权重衰减）下沉到“分片级别”，并通过 `reduce_scatter` 与 `all_gather` 在每步内完成“分片更新+全量一致”。
- 这套实现兼顾了训练效率与内存占用，适合大模型预训练场景下的分布式优化。