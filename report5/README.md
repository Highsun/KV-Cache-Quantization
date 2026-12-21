# 实验 01 · FP8 KV Cache 量化 ｜ 5 号报告组

[项目首页](../README.md) · [实验报告](Report.pdf) · [分析依据与测量源码快照](https://github.com/Highsun/KV-Cache-Quantization/tree/edd592a5565d1bd99045e8daf7009350f9c22c08)

本目录保留测量时的报告、提案、统计表和图。原始日志中的终端进度条包含回车符，报告行号按 Python 文本分行计数。在 GitHub 上可搜索 `GPU KV cache size:` 定位容量，搜索 `CUDA compiler and CUDA toolkit headers are incompatible` 定位失败原因。

## 交付物

- [Proposal.pdf](Proposal.pdf) 为按已完成的项目方案整理的一页提案与测量计划。[Proposal.md](Proposal.md) 可单独编辑。
- [Report.pdf](Report.pdf) 为 8 页 A4 报告。[Report.md](Report.md) 包含同一正文和表格，插图使用相对路径。
- [分析脚本](analysis/analyze.py) 从原始 JSON 和日志生成 11 个 CSV 与一份核对记录。[作图脚本](analysis/figures.py) 导出 4 张矢量 PDF 和高清 PNG。[报告源码](analysis/report.py) 排版两份 PDF 并生成 Markdown。
- [演示脚本](analysis/demo.py) 直接读取原始记录，现场复算第 8 页的两个结果，无需中间表格。
- [分层误差](figures/01_attention.png) · [载荷](figures/02_storage.png) · [读取耗时比](figures/03_time.png) · [服务时延变化](figures/04_service.png)

## 复算

使用 Python 3.11 或更高版本。现场复算用 `demo.py`，只需要当前目录树中的实验数据。完整分析默认使用包含 `edd592a` 的 Git 克隆，无需模型、GPU 或 PyTorch。以下命令从仓库根目录执行，输出与归档表格分开。

```bash
python report5/analysis/demo.py
python report5/analysis/analyze.py --out report5/recheck-tables
```

展示版精简了 `cli.py` 与 `kv_cases.py`。分析脚本先核对输入中的源码。如果这两个驱动已变化，脚本通过 Git 只读提取 `edd592a` 中的对应文件，并对照归档环境记录。量化实现仍直接核对输入文件。新生成的 `checks.json` 用 `review.source_origins` 记录核对来源，`input_sha256` 记录实际读取的输入文件。

若使用浅克隆或只下载了展示版 ZIP，完整分析请直接读取 [固定提交的 GitHub ZIP](https://github.com/Highsun/KV-Cache-Quantization/archive/edd592a5565d1bd99045e8daf7009350f9c22c08.zip)。将下载的仓库快照命名为 `source.zip`，放在 `report5/` 的同级目录，从该目录运行。

```bash
python report5/analysis/analyze.py --source source.zip --out report5/recheck-tables
python report5/analysis/demo.py --source source.zip
```

`--source` 同样接受实际仓库路径或任意文件名的 GitHub ZIP。分析脚本默认重建 `report5/tables/` 中的同名结果，可以用 `--out` 指定临时表格目录。下游作图和排版默认读取 `report5/tables/`。

演示应得到 4096 Token 第 35 层 E4M3FN 逐头 Attention 相对 L2 为 5.61770515%。同长度 BF16 与 FP8 服务的 TPOT 中位数分别为 9.560103 和 9.265408 ms/Token，变化为 −3.0825%。

## 重建图表与报告

建议在独立 Python 环境内执行。固定版本使用 ReportLab 4.4.9 和 Windows 微软雅黑常规、粗体。其他平台可将环境变量 `KV_FONT` 和 `KV_BOLD` 设为支持简体中文的 TrueType 字体路径。不同字体的字宽可能影响分页。命令行能找到 Poppler 的 `pdftoppm` 时，作图脚本还会生成 260 dpi PNG。没有 Poppler 时矢量图及报告仍可生成。

```bash
python -m pip install -r report5/requirements.txt
python report5/analysis/figures.py
python report5/analysis/report.py
```

重建会覆盖自动生成的 PDF、图和 Markdown。单独修改 Markdown 前请另存一份。若要修改报告并重新生成固定版式 PDF，请改 `report.py` 中对应章节。正文、标题和解释对应本次固定证据，若改变数据集，需要重新核实文字结论。

## 从哪一条记录算起

| 证据 | 项目内位置 | 用法 |
| --- | --- | --- |
| 本地正式数据 | `results/member2_1215/01-local.json`、`01-local-e5m2.json` | 各用同一文件的 BF16 基线。校验 seed、输入、形状、限值和每阶段三个不同轮号 |
| 试跑 | `results/member2_1215/01-smoke.json` | 只说明正确性及排期，未进入正式统计 |
| 服务配对 | `results/service-run-dv6hinpb/` | 对照两份 .sh、.log 和 .json，逐字节核对 input.json，逐轮核对 prompt ID、APC 和实际计算 Token |
| 失败记录 | `results/service-run-fcb8z8h3/fp8.log` 中搜索 `CUDA compiler` | 预填充编译失败，未配对的 BF16 结果也排除 |
| 独立复核 | `review4/` | 读取 CPU 测试、三头算例、449 条历史核对记录（443 个不同检查项），使用 errors.csv 和 service_rounds.csv 交叉检查独立计算结果 |
| 本组实现及教师驱动 | `src/inference_labs/` | 核对 lab01_quant.py、kv_cases.py、cli.py 的 SHA-256 与 2 号环境记录 |

分析脚本针对本次归档执行完整性检查。若正式文件有缺项、轮号异常、未通过门槛、输入不匹配或哈希异常，脚本报错并停止写入新表。应核实原始数据与版本，不要沿用此前统计。检出目录的 Windows 换行允许转回 LF 后核验，磁盘文件保持原样。归档中五个 JSON 的摘要见 `review4/audit.json`。本目录不重复打包模型、原始 JSON 或服务日志。

## 表格口径

| 文件 | 行数 | 单位和统计量 |
| --- | ---: | --- |
| [storage.csv](tables/storage.csv) | 54 | 每条件 K+V 码值、Scale、BF16 及命中时载荷，单位 B。saving_pct 为百分数 |
| [errors.csv](tables/errors.csv) | 36 | 每个 FP8 条件的 K、V、Attention 相对 L2，均为比值 |
| [error_norms.csv](tables/error_norms.csv) | 108 | 差值范数、参考范数、相对 L2 复算值与上限 |
| [local_rounds.csv](tables/local_rounds.csv) | 486 | 必测阶段 378 条，已恢复副本命中 108 条。记录 CUDA、wall 毫秒和显存字节 |
| [stages.csv](tables/stages.csv) | 162 | 每个格式 × 长度 × 层 × 路径 × 阶段有 3 轮，列中位、最小、最大值 |
| [stages_by_length.csv](tables/stages_by_length.csv) | 54 | 固定格式、长度、路径和阶段，汇总三层各自的三轮中位数 |
| [read_ratios.csv](tables/read_ratios.csv) | 36 | 同文件、层、长度的完整读取与 BF16 直接读取中位数之比，超过 1 表示更慢 |
| [by_variant.csv](tables/by_variant.csv) | 4 | 每组 9 个条件的误差和读取耗时比的中位数与范围 |
| [service_rounds.csv](tables/service_rounds.csv) | 18 | 排除 warmup。首包到达时间为 TTFT，首末包间隔除以首批之后的输出数得到 TPOT |
| [service_summary.csv](tables/service_summary.csv) | 6 | 各配置、长度的容量及 TTFT、TPOT 三轮中位数和范围 |
| [service_changes.csv](tables/service_changes.csv) | 3 | (FP8 中位数 / BF16 中位数 − 1) × 100%，各轮的输出同位置 ID 匹配数 |
| [checks.json](tables/checks.json) | — | 输入哈希、试跑、相对误差改善次数、服务容量、测试及复核计数 |

FP8 的 `decode_then_attention` 对照 BF16 的 `attention`。仅读取阶段的部分码值在计时外翻转符号，正确性使用原始张量。比值按全精度计算。时延在同一输入上重复三轮，无法估计不同用户输入间的差异。服务 Scale 为默认标量 1.0 的判断来自配置和文档推断，未直接记录运行时数值。

## 参考与复跑

- 课程规范见 [实验 01](../topics/01-kv-quantization.md) 和 [复现手册](../workflow.md)。工程原始测量环境及指令见 [2 号说明](../results/member2_1215/README.md)、[3 号说明](../docs/3号-vLLM对照.md) 与 [4 号复现说明](../review4/复现说明.md)。
- [vLLM 0.32.0 的量化 KV Cache 文档](https://docs.vllm.ai/en/v0.32.0/features/quantization/quantized_kvcache/) 与 [Triton 读取路径](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/attention/ops/triton_unified_attention.py#L1118-L1123) 说明了默认缩放及后端行为。
- 5 号完成离线统计与交叉核对，未重新租用或运行 GPU。模型权重未独立验哈希。若重新测量，请为两组服务及本地实验使用新的结果路径，保留本次归档。
