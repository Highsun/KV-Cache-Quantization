# KV Cache Quantization

**Qwen3-4B · FP8 KV Cache 量化**

算法分析与设计课程实验 01 · NVIDIA GeForce RTX 4090 D

[实验报告 · 10 页 PDF](report5/Report.pdf) · [在线阅读](report5/Report.md) · [实验提案](report5/Proposal.pdf) · [量化实现](src/inference_labs/lab01_quant.py) · [复现实验](workflow.md)

将 Attention 的键和值从 BF16 压缩到 FP8，能节省多少存储？按头缩放一定更准吗？读取和生成会更快吗？我们在真实 Qwen3-4B 层张量上比较了两种 FP8 格式与两种缩放粒度，又在固定 4 GiB 缓存池下测量了 vLLM 的服务表现。

## 主要发现

| 观察对象 | 实测结果 | 原始依据 |
| --- | --- | --- |
| 单层 K/V 存储 | 4096 Token 时，BF16 占 16 MiB，FP8 逐头占 8 MiB + 64 B，含 K 和 V 的缩放因子。 | [存储表](report5/tables/storage.csv) |
| Attention 精度 | 18 对条件中 E4M3FN 误差均低于 E5M2。逐头相对逐张量仅在 8 对中降低误差。 | [逐条件误差](report5/tables/errors.csv) |
| 本地完整读取 | 36 个 FP8 条件均通过误差筛查。显式反量化再做 Attention 的 CUDA 耗时中位数为各自 BF16 基线的 1.39～2.27 倍。 | [读取耗时比](report5/tables/read_ratios.csv) |
| 服务容量 | 固定 4 GiB，BF16 可缓存 29,120 Token，FP8 E4M3 可缓存 58,240 Token。实际并发吞吐量未测。 | [服务启动日志与请求](results/service-run-dv6hinpb/) |

![两种 FP8 格式和两种缩放粒度在不同层、不同长度下的 Attention 相对 L2 误差](report5/figures/01_attention.png)

### 服务时延

每个长度使用一条固定输入，预热后串行测量 3 轮，每轮生成 64 个 Token。表中列出中位数，变化率按照 FP8 相对 BF16 计算。TTFT 表示首 Token 延迟，TPOT 表示首批之后每个 Token 的平均延迟。

| 输入 Token | TTFT · BF16 → FP8（ms） | 变化 | TPOT · BF16 → FP8（ms/Token） | 变化 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 50.30 → 52.62 | +4.61% | 9.059 → 9.001 | −0.64% |
| 2048 | 153.36 → 150.55 | −1.84% | 9.294 → 9.157 | −1.47% |
| 4096 | 324.42 → 317.58 | −2.11% | 9.560 → 9.265 | −3.08% |

本地实验调用本组的量化与反量化函数。服务实验使用 vLLM 的 Triton 注意力后端。两组测量各有自己的 BF16 基线。归档服务先测 FP8，再测 BF16，时延差异可能受运行顺序影响。每种长度只有一条合成输入，结论限于本次测量。[查看中位数与范围](report5/tables/service_summary.csv)

## 快速复算

使用 Python 3.11 或更高版本，在仓库根目录执行。以下两条命令从已有 JSON 和日志读取数据，只需标准库。

```bash
python report5/analysis/demo.py
python audit_service01.py
```

第一条命令可复算 4096 Token、第 35 层 E4M3FN 逐头 Attention 相对 L2 误差 **5.617705%**，以及该输入长度的服务 TPOT 变化 **−3.08%**。第二条命令逐轮核对服务数据。完整统计与画图步骤见 [报告复算说明](report5/README.md)。

## 安装与测试

选择已安装 PyTorch 且支持两种 FP8 类型的环境。CPU 测试无需下载模型。正式 GPU 环境与命令见 [AutoDL 配置](autodl-setup.md) 和 [实验流程](workflow.md)。

```bash
python -m pip install -e ".[dev,models]"
python -m pytest -m student tests/student/test_lab01.py review4/test_boundaries.py
```

[归档日志](review4/tests.log)记录了 4 项公开测试和 18 项自选测试。当前版本直接运行 `python -m pytest` 还会检查结果文件写入、异常中断和输入校验。

## vLLM 参考对照

两组独立启动 vLLM 0.32.0，使用 BF16 权重、`TRITON_ATTN`、块长 16、最大长度 4608、TP=1、4 GiB 缓存池，关闭前缀缓存。两组只改变 `--kv-cache-dtype`，取值为 `auto` 和 `fp8_e4m3`。

[服务脚本](service01.py)的 `plan` 模式打印命令，`run` 模式执行测量。新测量默认先 BF16 后 FP8，传入 `--fp8-first` 可复现归档顺序。详见 [服务配置、失败记录与复算](docs/3号-vLLM对照.md)。

## 分工与证据

| 工作 | 实现与记录 |
| --- | --- |
| 1 号 · FP8 实现 | [算法与接口说明](docs/FP8量化实现说明文档.md) · [量化源码](src/inference_labs/lab01_quant.py) |
| 2 号 · GPU 测量 | [环境、试跑与正式矩阵](results/member2_1215/) · [E4M3FN](results/member2_1215/01-local.json) · [E5M2](results/member2_1215/01-local-e5m2.json) |
| 3 号 · 服务对照 | [正式配对](results/service-run-dv6hinpb/) · [编译失败记录，已排除](results/service-run-fcb8z8h3/) |
| 4 号 · 独立复核 | [手算与边界](review4/手算与测试记录.md) · [验收记录](review4/验收核对结果.md) · [独立复算](review4/recalculation.md) |
| 5 号 · 分析与报告 | [分析脚本](report5/analysis/) · [图表](report5/figures/) · [统计表](report5/tables/) · [报告](report5/Report.pdf) |
| 6 号 · 全层量化与混合精度 | [实验四、五与复现说明](experiments6/README.md) · [基础检索](results/member6_1224/basic/) · [相似编号与两跳检索](results/member6_1224/dense/) |

[实验 01 题目契约](topics/01-kv-quantization.md)规定接口和验收标准。模型前向、张量提取、SDPA 参考路径、计时、服务采集与结果写入沿用课程框架。本组完成量化、边界测试、服务编排、数据复核和报告。展示版精简了公共入口，测量时的源码与证据保留在[固定快照](https://github.com/Highsun/KV-Cache-Quantization/tree/edd592a5565d1bd99045e8daf7009350f9c22c08)。
