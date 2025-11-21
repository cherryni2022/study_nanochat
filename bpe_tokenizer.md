# NanoChat BPE 分词器实现总览（rustbpe + tiktoken）

本文梳理项目中的分词器整体设计与实现细节，覆盖训练与推理路径、Rust 与 Python 两端的关键逻辑、参数与性能建议、持久化与测试一致性。阅读完可独立理解并复现整个 tokenizer 流程。

- 代码入口与位置
  - Python 封装与使用：`nanochat/tokenizer.py`
  - 训练脚本：`scripts/tok_train.py`
  - Rust 实现：`rustbpe/src/lib.rs`
  - 测试与对齐：`tests/test_rustbpe.py`

---

## 总览与设计目标

- 目标：提供 GPT-4 风格的字节级 BPE 分词器。
- 方案：
  - 训练用自研 Rust 模块 `rustbpe`（高效计数与合并，`rayon` 并行）。
  - 推理用 `tiktoken.Encoding`（成熟、快速、多线程批量编码）。
- 两种实现并存：
  - `HuggingFaceTokenizer`（HF `tokenizers`，既能训练也能推理，主要用于参考对齐）。
  - `RustBPETokenizer`（训练用 `rustbpe`，推理用 `tiktoken`，为默认路径）。

---

## 关键术语

- `SPLIT_PATTERN`：预分词正则，先将文本分块，再做字节级 BPE 合并。
- `merges`：BPE 合并字典，记录一对 token-id 合并为新 token-id 的映射。
- `mergeable_ranks`：`tiktoken` 所需的字节→token-id 映射（含初始 256 字节与合并后的新 token 字节）。
- `SPECIAL_TOKENS`：特殊标记集合（如 `<|bos|>`、对话边界符等），不参与训练，推理时追加到词表末尾。

---

## 训练数据流（`scripts/tok_train.py`）

- 参数（CLI）：
  - `--max_chars`：训练语料的总字符上限（默认 10B，建议先降到 1e8~1e9）。
  - `--doc_cap`：单文档最大字符数（默认 10_000，避免超长文本导致偏置与内存抖动）。
  - `--vocab_size`：词表大小（默认 65536，入门推荐 32768）。
- 文本迭代：
  - 通过 `nanochat.dataset.parquets_iter_batched(split="train")` 迭代训练数据。
  - 对每个文档执行右侧截断至 `doc_cap` 字符，并累计到 `max_chars` 达到后停止。
- 训练调用：
  - `RustBPETokenizer.train_from_iterator(text_iter, args.vocab_size)`。
- 持久化：
  - 基目录：`nanochat.common.get_base_dir()`，默认位于用户缓存目录（如 `~/.cache/nanochat`）。
  - 保存目录：`<base_dir>/tokenizer/`。
  - 工件：
    - `tokenizer.pkl`：分词器封装（Python 端，包含 `tiktoken.Encoding` 的建构信息）。
    - `token_bytes.pt`：每个 token 的字节长度缓存，用于评估“每字节比特”（Bpb）指标。
- 训练后自检：
  - 随机文本的 `encode` 与 `decode` 必须一致（脚本内置断言）。

---

## 预分词正则（GPT-4 风格，略做调整）

- 位置：`nanochat/tokenizer.py` 的 `SPLIT_PATTERN`。
- 模式：
  - `r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"`
- 与 GPT-4 的差异：
  - GPT-4 原模式多为 `\p{N}{1,3}`；本项目调整为 `\p{N}{1,2}`，以避免在较小词表下对长数字串过度占用 token 空间（尚未系统验证，属经验优化）。
- 作用：
  - 先按语言字符、数字、标点与空白进行切块；随后对每个切块执行字节级 BPE 合并。

---

## Python 端封装（`nanochat/tokenizer.py`）

### `SPECIAL_TOKENS`

- 列表包含：`<|bos|>`、`<|user_start|> ... <|assistant_end|>`、`<|python_start|> ... <|python_end|>`、`<|output_start|> ... <|output_end|>`。
- 训练不参与；推理（构建 `tiktoken.Encoding`）时追加到词表尾部并分配 id。

### `HuggingFaceTokenizer`

- 使用 HF `tokenizers` 构建 BPE：
  - 模型：`BPE(byte_fallback=True, unk_token=None, fuse_unk=False)`。
  - 预分词：`Regex(SPLIT_PATTERN)` + `ByteLevel`。
  - 解码器：`ByteLevel`。
  - 训练器：`BpeTrainer(vocab_size=..., initial_alphabet=ByteLevel.alphabet(), special_tokens=...)`。
- 主要用于参考实现与对齐测试。

### `RustBPETokenizer`

- 训练：
  - 调用 `rustbpe.Tokenizer().train_from_iterator(iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)`。
  - `vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)`，必须 `>= 256`。
- 构建推理编码器（`tiktoken`）：
  - `pattern = tokenizer.get_pattern()`（保证训练/推理正则一致）。
  - `mergeable_ranks_list = tokenizer.get_mergeable_ranks()` 并转换为 `dict[bytes, int]`。
  - 特殊标记映射：将它们的 id 放在 `mergeable_ranks` 后连续分配。
  - 构建 `tiktoken.Encoding(name="rustbpe", pat_str=pattern, mergeable_ranks=..., special_tokens=...)`。
- 推理：
  - 单条：`encode(text)` / `decode(ids)`。
  - 批量并行：`enc.encode_ordinary_batch(texts, num_threads=...)`（建议将 `num_threads` 设为逻辑核数）。
- 持久化：
  - `save(tokenizer_dir)` 写出 `tokenizer.pkl` 与 `token_bytes.pt`（便于后续评估）。
- 默认获取：
  - `get_tokenizer()` 返回 `RustBPETokenizer.from_directory(<base_dir>/tokenizer)`。

---

## Rust 端核心实现（`rustbpe/src/lib.rs`）

### 结构体

```rust
#[pyclass]
pub struct Tokenizer {
    pub merges: StdHashMap<Pair, u32>, // 合并规则：(left_id, right_id) -> new_id
    pub pattern: String,               // 训练时使用的正则模式字符串
    compiled_pattern: Regex,           // 已编译的正则，提高分块性能
}
```

### 训练入口：`train_from_iterator`

- 签名（带默认参数与 Python 绑定）：
  - `train_from_iterator(iterator, vocab_size, buffer_size=8192, pattern=None)`。
- 关键流程：
  1) 选择正则模式：使用传入 `pattern` 或默认 `GPT4_PATTERN`，并编译为 `Regex`。
  2) 在 GIL 下将 Python 迭代器补充至 Rust `Vec<String>` 缓冲区（大小 `buffer_size`）。
  3) 释放 GIL，在 Rust 中并行处理：对每个文本分块并累计全局 `counts`（`AHashMap<CompactString, i32>`）。
  4) 将唯一分块转为 `Word`（字节→`u32` id 列表）与对应 `counts`，进入核心增量训练。

### 核心增量训练：`train_core_incremental`

- 目标：执行 `num_merges = vocab_size - 256` 次合并，得到最终 `merges` 映射。
- 初始计数与更新位置：
  - `count_pairs_parallel(&words, &counts)` 统计各相邻对出现次数，并收集“需要更新的词位置”（where-to-update）。
- 构建优先队列（堆）：
  - 使用 `OctonaryHeap` 存储 `MergeJob { pair, count, pos }`，按出现次数等优先信息选择下一次合并候选。
- 合并循环：
  - 反复选择“收益最大”的 `pair` 合并分配新 `token_id`，更新对应 `Word` 的相邻关系与全局 `pair_counts` / 更新位置。
  - 按需记录日志（`log::info!`），便于观察进度（通过 `pyo3_log` 转发到 Python）。
- 复杂度与优化：
  - 通过并行计数与局部更新避免每轮全量重算，整体优于朴素实现。

### 导出与推理

- `get_pattern()`：返回训练期间使用的正则模式字符串。
- `get_mergeable_ranks()`：生成 `Vec<(Vec<u8>, u32)>`，包含：
  - 初始 256 个字节 token（`0..255`）。
  - 按 token-id 递增排序的合并结果；逐步拼接出每个新 token 的字节串。
- `encode(text)`：纯 Rust 推理（主要用于一致性测试）：
  - 用 `compiled_pattern` 找到每个分块，转为 `u32` 字节 id 列表。
  - 迭代查找可合并的相邻对，并选择“优先级最高”（token-id 最小）的合并，直到无可合并对。
  - 将各分块的 id 串联，得到最终编码。
- Python 模块导出：`#[pymodule] fn rustbpe(...)`，并通过 `pyo3_log::init()` 将 Rust 日志转发到 Python `logging`。

---

## `tiktoken` 推理实现与并行

- 构造：`tiktoken.Encoding(name, pat_str, mergeable_ranks, special_tokens)`。
- 单条编码：
  - 按 `pat_str` 预分词；以原始字节为初始 token；根据 `mergeable_ranks` 在热路径进行邻接合并；附带特殊标记处理。
- 批量并行：
  - `encode_ordinary_batch(texts, num_threads=...)` 将多条输入分发到线程池，各自独立完成编码，吞吐随 `num_threads` 近线性提升。
- 数据结构共享：
  - `pat_str` 与 `mergeable_ranks` 只读共享，线程间无写冲突；调度开销低。

---

## 文件与持久化

- 目录：`<base_dir>/tokenizer/`（`base_dir` 来自 `nanochat.common.get_base_dir()`）。
- 文件：
  - `tokenizer.pkl`：包含足以重建 `RustBPETokenizer` 的信息（`pat_str`、`mergeable_ranks`、`special_tokens` 等）。
  - `token_bytes.pt`：`torch.save` 的张量文件，记录 `token_id -> 字节长度`，用于计算 Bpb 指标。
- 加载：
  - `RustBPETokenizer.from_directory(tokenizer_dir)` 返回可用的推理分词器。

---

## 测试与一致性（`tests/test_rustbpe.py`）

- 对比了四套实现：参考 Python、优化 Python、HuggingFace、RustBPE。
- 确认：合并表、词汇字节、编码结果完全一致；并验证导出到 `tiktoken` 后推理结果一致。
- 提供了轻量性能基准与接口测试用例（可借此快速自检）。

---

## 参数与性能建议

- 词表大小：
  - 入门：`32768`（训练/推理更快，Mac 体验佳）。
  - 完整：`65536`（更细粒度，训练更久）。
- 语料规模：
  - 快速体验：`--max_chars 50_000_000 ~ 100_000_000`。
  - 正式：`--max_chars 1_000_000_000`（约 1GB 文本）。
- 文档截断：`--doc_cap 5000 ~ 10000`。
- 并行：
  - 训练：`buffer_size` 默认 8192；如内存紧张或吞吐调整，可传 4096/16384（需在 Python 侧传入）。
  - 推理：批量走 `encode_ordinary_batch(texts, num_threads=逻辑核数)`。
- 正则一致性：
  - 训练与推理必须使用同一 `SPLIT_PATTERN`；本项目已在训练后从 Rust 端取回 `get_pattern()` 并传给 `tiktoken`，无需额外处理。

---

## 常见坑与应对

- 在 Intel Mac（`x86_64-apple-darwin`）上安装 `torch==2.9.0` 失败：
  - 该版本官方仅提供 `macosx_arm64` 轮子。
  - 解决：若只需编译 `rustbpe`，使用干净虚拟环境仅安装 `maturin` 即可；若确需本机 `torch`，考虑 Conda 的 CPU 版或降到旧版（功能可能受限）。
- 训练耗时过长：
  - 默认 `--max_chars=10B` 会很慢，建议从 `1e8~1e9` 起步。
- 模式不一致：
  - 确保不要手动改 `SPLIT_PATTERN` 后又复用旧的 `tokenizer.pkl`；重训并重新加载。

---

## 使用示例

### 编译安装 Rust 扩展

```bash
# 准备虚拟环境（示例）
python3.11 -m venv .venv-bpe && source .venv-bpe/bin/activate
pip install maturin

# 编译安装 rustbpe
maturin develop --release --manifest-path rustbpe/Cargo.toml

# 自检
python -c "import rustbpe; print(rustbpe.__file__)"
```

### 训练分词器（小规模）

```bash
python -m scripts.tok_train \
  --max_chars 100_000_000 \
  --doc_cap 5000 \
  --vocab_size 32768
```

- 训练结束后检查：`~/.cache/nanochat/tokenizer/{tokenizer.pkl, token_bytes.pt}`。

### 推理与批量并行

```python
from nanochat.tokenizer import get_tokenizer

# 加载已训练的分词器
tok = get_tokenizer()

# 单条
ids = tok.encode("Hello 世界!")
text = tok.decode(ids)

# 批量并行（tiktoken 内部多线程）
texts = ["foo", "bar", "baz"]
ids_batch = tok.enc.encode_ordinary_batch(texts, num_threads=8)
```

---

## 设计决策备忘

- 字节级 BPE（`byte_fallback=True`）：保证任意 Unicode 文本可编码为字节并参与合并。
- 特殊标记不参与训练：避免影响合并统计；推理时统一追加，保持语义与稳定性。
- 数字分块限制为 `{1,2}`：倾向于在较小词表下减少数字串对 token 空间的占用。
- `tiktoken` 作为推理引擎：成熟稳定，批量并行吞吐显著提升。

---

## 进一步阅读与定位

- Python 封装与默认行为：`nanochat/tokenizer.py`
- 训练脚本与持久化：`scripts/tok_train.py`
- Rust 实现细节：`rustbpe/src/lib.rs`
- 一致性与性能测试：`tests/test_rustbpe.py`
- 项目目录结构与缓存位置：`nanochat/common.py`（`get_base_dir()`）

如需我根据你的机器与数据规模给出“可跑通且耗时可控”的参数模板，或做一次端到端小样本训练与评估，请告知你的硬件（逻辑核数/MPS 支持）与目标词表大小，我可以提供具体指令与预计耗时。

---

## RustBPE 详解（模块图与流程图）

### 模块与数据结构关系图

```mermaid
classDiagram
    class Tokenizer{
      +StdHashMap<Pair,u32> merges
      +String pattern
      -Regex compiled_pattern
      +train_from_iterator(iterator, vocab_size, buffer_size=8192, pattern)
      -train_core_incremental(words, counts, vocab_size)
      +get_pattern() String
      +get_mergeable_ranks() Vec<(Vec<u8>, u32)>
      +encode(text:&str) Vec<u32>
    }

    class Word{
      -Vec<u32> ids
      +pairs() Iterator<Pair>
      +merge_pair(pair:Pair, new_id:u32) Vec<(Pair,i32)>
    }

    class MergeJob{
      +Pair pair
      +u64 count
      +AHashSet<usize> pos  // 该 pair 可能出现的词索引集合
      +Ord/PartialOrd: Max-heap by count; ties -> ascending pair
    }

    class OctonaryHeap{
      +push(MergeJob)
      +pop() MergeJob
    }

    class Utils{
      +count_pairs_parallel(words, counts)
      +type Pair = (u32,u32)
    }

    Tokenizer --> Word : uses
    Tokenizer --> OctonaryHeap : uses
    Tokenizer --> Utils : uses
    MergeJob --> Utils : uses Pair
```

说明要点：
- `Pair`：`(u32, u32)`，表示相邻两 token 的组合。
- `merges`：最终的合并映射，`Pair -> new_id`；`new_id` 也是 rank（越小优先级越高）。
- `Word`：以 `ids: Vec<u32>` 表示一个分块的字节序列（初始为 0..255）。
- `MergeJob`：堆工作项，携带 `pair` 当前全局计数 `count` 与可能出现位置 `pos`，按“计数最大优先；计数相同时 pair 升序”排序。
- `OctonaryHeap`：8 叉堆结构，降低堆高度与比较成本。

### 训练逻辑流程图

```mermaid
flowchart TD
    A[Python 文本迭代器] --> B{GIL 下填充缓冲}
    B --> C[释放 GIL 并行: 正则分块 + 本地计数]
    C --> D[汇总全局 counts]
    D --> E[唯一分块 -> Word(ids) + counts]
    E --> F[count_pairs_parallel]
    F --> G[构建 OctonaryHeap(MergeJob)]
    G --> H{合并循环}
    H -->|选计数最大 pair| I[分配 new_id]
    I --> J[对相关 Word 执行 merge_pair]
    J --> K[更新 pair_counts + where_to_update]
    K --> G
    H -->|完成 num_merges| L[得到 merges]
    L --> M[get_mergeable_ranks]
    M --> N[tiktoken.Encoding]
```

### 核心方法与行为

- `count_pairs_parallel(words, counts)`：并行统计所有唯一 `Word` 的相邻对计数，返回：
  - `pair_counts: AHashMap<Pair, i32>` 全局计数；
  - `where_to_update: AHashMap<Pair, AHashSet<usize>>` 需要处理该 pair 的词索引集合。

- `train_core_incremental(words, counts, vocab_size)`：增量合并主循环。
  - 用 `pair_counts` 和 `where_to_update` 构堆；
  - 每次从堆顶取出计数最大且“未过期”的 `MergeJob`；
  - 为该 `pair` 分配 `new_id = 256 + merges_done` 并写入 `self.merges`；
  - 在所有包含该 pair 的词上执行 `Word::merge_pair`，收集本词的 `(Pair, delta)` 计数变化；
  - 以该词频次 `counts[word_idx]` 加权，将变化加到 `pair_counts`，并把受影响的 pair 重新推回堆；
  - 重复直至完成 `num_merges = vocab_size - 256`。

- `Word::merge_pair(pair, new_id)`：对单词局部进行不可重叠的批量合并，并返回本词局部的 pair 计数增量：
  - 删除旧对及其邻接对，`delta = -1`；
  - 添加新对及其邻接对，`delta = +1`；
  - 返回 `Vec<(Pair, i32)>`，供全局累加。

- `get_mergeable_ranks()`：按 `merged_id` 升序逐步重建每个 token 的字节串，输出 `Vec<(bytes, id)>` 供 `tiktoken` 用。

- `encode(text)`（纯 Rust 推理）：
  - 用 `compiled_pattern` 分块，每块转为基础字节 id 列表；
  - 在块内循环选择可合并对中字面 `new_id` 最小者进行合并（体现训练 rank 优先级），直到无可合并对；
  - 串联各块的 id 得到最终编码。

### 并行与性能细节

- 缓冲填充在 GIL 下进行；正则分块与本地计数在 Rust 端并行完成（`rayon`）。
- 初始统计并行化显著降低首轮构建成本；
- 增量更新仅触达受影响词与其邻接对，避免全局重扫；
- `OctonaryHeap` 提升堆操作吞吐；过期项跳过机制减少无效工作；
- 日志通过 `pyo3_log::init()` 转发到 Python `logging`，便于追踪训练进度。

### 关键不变量

- `vocab_size >= 256`；
- 新 `token_id` 连续且唯一；
- 每个 `Pair` 最多映射到一个 `new_id`；
- 训练/推理正则一致（通过 `get_pattern()` 保证）；
- 特殊标记不参与训练，只在推理端追加到词表尾部。

### 小例：局部合并的计数变化直觉

假设 `Word.ids = [A, B, C]`，且合并 `pair=(A,B)->X`：
- 删除旧对：`(A,B)`、与其邻接 `(? ,A)`、`(B, ?)` 的计数在本词内 `-1`；
- 添加新对：`(X,C)` 和 `(? ,X)` 在本词内 `+1`；
- 按该词的出现次数加权累加到全局 `pair_counts`。

以上行为与 `lib.rs` 中 `merge_pair` 返回的 `(Pair, i32)` 变化向量一致（容量预留约 6，覆盖左右邻接的增减）。
## 在 macOS 上仅测试 tokenizer 的本地环境搭建与执行步骤（不安装 PyTorch）

该小节旨在帮助你在本地 macOS（Intel 或 Apple Silicon）上只执行分词器相关测试：成功编译并安装 `rustbpe`、运行 `tests/test_rustbpe.py` 的正确性与接口测试，且不安装 PyTorch。

- 关键背景：
  - 使用 `maturin develop` 会尝试解析并安装项目根目录 `pyproject.toml` 的所有依赖，其中包含 `torch>=2.8.0` 与部分版本固定的包，这在 macOS Intel + Python 3.13 的环境上无法满足，导致安装失败。
  - 为避免该问题，采用“先构建 `rustbpe` wheel，再以 `--no-deps` 安装”的方式，绕开根依赖解析；同时在测试层提供一个仅包含 `get_base_dir()` 的轻量替身，屏蔽对 `nanochat.common` 中顶层 `import torch` 的需求。

### 步骤概览

1) 仅使用 venv，避免 Conda 与 venv 同时激活

- 如果你的终端提示是 `(.venv) (base)`，说明 venv 与 Conda 同时激活，`maturin` 会直接拒绝执行。
- 退出 Conda，仅保留 venv：
  - `conda deactivate` 直到提示符不再显示 `(base)`
  - 可选清理（如仍存在）：`unset CONDA_PREFIX CONDA_DEFAULT_ENV`
- 激活 venv：
  - `source .venv/bin/activate`
- 验证环境只剩 venv：
  - `python -c "import sys,os; print(sys.executable); print('VIRTUAL_ENV=',os.environ.get('VIRTUAL_ENV')); print('CONDA_PREFIX=',os.environ.get('CONDA_PREFIX'))"`

2) 安装最小依赖（不含 torch）

- 升级打包工具：
  - `pip install -U pip setuptools wheel`
- 安装测试所需最小包：
  - `pip install maturin pytest regex tokenizers tiktoken requests`

3) 编译并安装 `rustbpe`（绕开项目根依赖）

- 构建 `rustbpe` 的 wheel：
  - `maturin build --release --manifest-path rustbpe/Cargo.toml`
- 安装生成的 wheel（不解析依赖，避免触发根项目的 `torch` 等依赖）：
  - `pip install --no-deps target/wheels/rustbpe-*.whl`
- 验证安装：
  - `python -c "import rustbpe; print('rustbpe import ok')"`

4) 在测试层屏蔽对 `torch` 的导入

- 说明：`tests/test_rustbpe.py` 仅需要 `nanochat.common.get_base_dir()`，但 `nanochat/common.py` 顶层包含 `import torch`，在不安装 PyTorch 的情况下会在导入阶段失败。我们在测试进程内提供一个轻量替身，仅暴露 `get_base_dir()`，不更改项目源码。
- 在 `tests` 目录中新建 `conftest.py`，内容如下（含注释）：

```python
# 在测试进程内提供 nanochat.common 的轻量替身，避免导入真实模块时触发 import torch
import os, sys, types

# 创建一个伪造的 nanochat.common 模块，只提供 get_base_dir
common_mod = types.ModuleType("nanochat.common")

def get_base_dir():
    # 与项目一致：~/.cache/nanochat 或 NANOCHAT_BASE_DIR
    base_dir = os.environ.get("NANOCHAT_BASE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "nanochat")
    os.makedirs(base_dir, exist_ok=True)
    return base_dir

# 将替身注入到 sys.modules，这样 `from nanochat.common import get_base_dir` 会命中这里
common_mod.get_base_dir = get_base_dir
sys.modules["nanochat.common"] = common_mod
```

5) 运行分词器测试（跳过慢测）

- 仅运行正确性与接口测试：
  - `pytest -q tests/test_rustbpe.py -k "test_correctness or test_interface" -s`
- 说明：
  - 测试会下载并缓存 `enwik8` 到 `~/.cache/nanochat/enwik8`（需要网络与 `requests`）。
  - 慢测（`@pytest.mark.slow`）会非常耗时，建议在本地环境先跳过。

6) 可选：最小冒烟脚本（不跑 pytest、不下载数据）

- 如需快速验证“Rust 端训练 + tiktoken 推理”闭环，可执行下述脚本：

```python
# Rust 端训练 + tiktoken 推理的最小闭环，不依赖 nanochat.common / torch
import rustbpe, tiktoken

text_iter = ["hello world! 123", "tokenizer smoke test.", "分词器冒烟测试。"]
vocab_size = 256 + 64  # 64 次合并足够验证逻辑
tok = rustbpe.Tokenizer()
tok.train_from_iterator(
    text_iter,
    vocab_size,
    pattern=r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

enc = tiktoken.Encoding(
    name="rustbpe",
    pat_str=tok.get_pattern(),
    mergeable_ranks={bytes(k): v for k, v in tok.get_mergeable_ranks()},
    special_tokens={},  # 冒烟测试不加特殊符号
)
sample = "hello world! 456"
ids = enc.encode(sample)
print("ids:", ids)
print("decode:", enc.decode(ids))
```

### 常见问题与排查

- `maturin develop` 报错 `Both VIRTUAL_ENV and CONDA_PREFIX are set`：
  - 退出 Conda：`conda deactivate`，确保仅激活 venv；必要时 `unset CONDA_PREFIX CONDA_DEFAULT_ENV`。
  - 如每次新终端都会自动激活 `(base)`：`conda config --set auto_activate_base false`，重开终端后再 `source .venv/bin/activate`。
- `maturin develop` 继续失败并提示安装 `torch>=2.8.0`：
  - 原因是它会尝试安装项目根依赖，建议改用“构建 wheel + `pip install --no-deps`”的方式安装 `rustbpe`（如上第 3 步）。
- 运行测试时报 `ImportError: torch`：
  - 确认已创建 `tests/conftest.py` 的轻量替身。该文件仅在测试进程内覆盖 `nanochat.common`，不影响项目源码。
- enwik8 下载失败或超时：
  - 确认网络可达，或先手工下载并放置到 `~/.cache/nanochat/enwik8` 路径。
- 可选环境变量：
  - 设置 `NANOCHAT_BASE_DIR` 可自定义缓存根目录，默认是 `~/.cache/nanochat`。

### 说明与建议

- 若后续需要在本机完整安装项目依赖并运行训练/评估脚本（例如 `scripts/tok_train.py`），建议：
  - 将 `torch` 调整为可选依赖并按平台选择性安装；或在 Conda 中安装一个可导入的 CPU 版 PyTorch，仅满足 `import`（不用于高版本训练）。
  - 在 Intel Mac + Python 3.13 的场景，`torch` 与部分固定版本的 `numpy` 并不兼容，避免 `pip install -e .` 或 `uv sync` 直接解析根项目依赖。