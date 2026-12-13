# qwen4-lowmem

**让 Qwen4-35B-A3B 在「跑不动」的机器上跑起来**——开着 Chrome 的 16GB Mac、8GB 显存的 Windows 笔记本，以及 8GB 机器到底能做什么的诚实地图。

[English](README.md)

Qwen4-35B-A3B 是混合专家（MoE）模型：总参数 35B，每 token 激活约 3B，每层 256 个专家、每 token 路由 8 个，外加一张 20.5B 参数的 n-gram 表格，每 token 只读 16 行。这种结构对低内存机器异常友好——前提是引擎配置对。大多数人第一步就失败了：引擎因为「可用内存下限」高于忙碌的 16GB 机器能腾出的量，直接拒绝加载。

这个仓库包含：

- **`qwen4_lowmem.py`**——零依赖 Python 工具：检测内存总量、当前可用内存、显卡显存；给出具体配置建议（量化、上下文长度、草稿头开/关）；打印 [Magnitude](https://magnitude.dev)（macOS）或 llama.cpp（Windows/Linux）的确切命令；可直接应用 Magnitude 配置并加载模型；可对任意 OpenAI 兼容接口测速。
- **`data/benchmarks.md`**——带出处的实测数据，严格区分「我们实测」「社区实测」「估算」。不编造基准。

## 快速开始

```bash
python3 qwen4_lowmem.py check     # 检测硬件，给出推荐配置
python3 qwen4_lowmem.py apply     # macOS + Magnitude：预览命令
python3 qwen4_lowmem.py apply --yes
python3 qwen4_lowmem.py bench     # 对本地接口测速（3 次）
```

## 三个关键结论

### 1. 16GB Mac 加载失败，是两个开关的问题，不是模型太大

Mac mini M4 16GB、Magnitude 0.3.28 实测（UD-IQ2_XXS 量化，磁盘占 23.4GB），四种配置各独立加载 3 次，Chrome 全程不动：

| 配置 | 加载成功率 | 解码速度（每次加载的中位数） |
|---|---|---|
| 64K + 草稿头 | 1/3 | 10.27 tok/s |
| 64K，关草稿头 | 3/3 | 11.20 / 9.94 / 9.82 tok/s |
| **32K，关草稿头** | **3/3** | **11.35 / 11.20 / 9.53 tok/s** |
| 32K + 草稿头 | 2/3 | 10.41 / 10.00 tok/s |

- Magnitude 的草稿 `auto` 是 **DFlash2**（下载 790MB，常驻 1.45GB）。开着它，加载下限是引擎口径 **4.24GB** 可用内存，64K 和 32K 一样——在忙碌的 16GB 机器上大约一半概率加载失败。
- 草稿头在这里是**净负收益**：同等专家常驻下快约 5%，但它那 1.45GB 把常驻压在下限。同样的内存拿来常驻专家更快（最好 11.35 对 10.41 tok/s）。
- 专家从 SSD 流式读取，常驻多少由加载那一刻的可用内存决定，之后不会变多。实测每 GB 常驻专家约 +0.77 tok/s，约 11.3 tok/s 饱和。趁机器安静时加载——同一配置不同次加载能差 1.8 tok/s。
- 一个怪癖：关草稿头且专家常驻较多时，几千 token 的长提示有时被拒绝（`context_exceeds_memory`）。常喂长输入的话，64K + 关草稿头是更稳的日用配置。

完整原始数据见 `data/benchmarks.md`。

### 2. 8GB 显存的 Windows 笔记本是低配里最快的

社区实测：8GB 显存 + 16GB 内存，llama.cpp 跑出 36–44 tok/s，靠的是 MoE 感知放置（稠密层上 GPU、专家放 CPU），而不是朴素的 `-ngl`。`check` 命令会打印完整命令行。关键细节：`--lazy-mode on`——21.8GB 的 GGUF 若在 16GB 机器上被完整 mmap 常驻，交换会让速度塌掉（实测 44 → 15.6 tok/s）。

### 3. 8GB 机器：原理可行，但还没有能装的引擎

Magnitude 的下限超过 8GB Mac 能提供的量，Strata 明确拒绝 16GB 以下的 Mac。但 iPhone 16 Pro Max（8GB）用定制引擎（[TensorFold](https://github.com/ThinkOffApp/tensorfold-iphone)，作者实测）跑这个模型约 6 tok/s：专家 SSD 流式、约 1.5GB 专家缓存、8-bit 稠密核心、短上下文。把这条路线移植到 8GB Mac 是这个项目顺理成章的 v2。在那之前，8GB 硬件上稠密 4B–8B 模型通常更实用，或者把 8GB 机器当瘦客户端，连局域网里 16GB 以上的机器。

## 试过没用的（附理由）

- **专家剪枝/合并**——流式引擎本来就很少读冷专家，删掉它们对解码速度几乎没影响。只对整模型必须常驻的场景有意义。
- **AirLLM 式层流式**——对这个模型比专家缓存慢一个量级。
- **KV 缓存量化**——40 层里只有 10 层有 KV；32K 时才 0.74GB。降上下文省同样的内存且零风险。
- **更小的量化（IQ1）**——质量明显下降（KLD 0.30 对 IQ2_XXS 的 0.19），省的下限开关就能免费省。

完整分析与出处见 `data/benchmarks.md`。

## 要求

- Python 3.9+，无依赖。
- macOS 路线：[Magnitude](https://magnitude.dev)，并从其目录下载 Qwen4-35B-A3B IQ2_XXS 模型（约 23GB 磁盘）。
- Windows/Linux 路线：较新的 llama.cpp master（Qwen4 支持来自 PR #33626）和 [unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 的 UD-IQ2_XXS + IQ4_NL n-gram 表。

## 许可

MIT。模型权重遵循 Qwen 许可；本仓库不含权重。
