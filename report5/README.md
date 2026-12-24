# 实验 01 · FP8 KV Cache 量化 ｜ 5 号报告组

[项目首页](../README.md) · [实验报告](Report.pdf) · [分析依据与测量源码快照](https://github.com/Highsun/KV-Cache-Quantization/tree/edd592a5565d1bd99045e8daf7009350f9c22c08)

[Report.pdf](Report.pdf) 共 10 页。第 1 至 7 页讨论量化方法、单层误差、存储开销和 vLLM 时延。第 8、9 页是 12 月 24 日补充的[实验四、五](../experiments6/README.md)，第 10 页给出复算示例、失败记录和结论。

## 交付物

- [Report.docx](Report.docx) 可以在 Word 中编辑。[Report.md](Report.md) 可在线阅读，插图使用相对路径。提交时以 PDF 分页为准。
- [Proposal.pdf](Proposal.pdf) 是与报告同版式的一页实验提案，含中英文摘要、测量计划、验收标准和补充实验。另有 [Word 版](Proposal.docx) 和 [Markdown 源稿](Proposal.md)。
- [单层与服务分析](analysis/analyze.py) 生成 11 个 CSV 和一份核对记录。[全层检索分析](analysis/retrieval.py) 读取 360 条 JSONL，生成另 2 个 CSV，逐项核对归档的 56 行汇总。
- [作图脚本](analysis/figures.py) 导出 6 张矢量 PDF 和高清 PNG。[报告源码](analysis/report.py) 和[排版脚本](analysis/paper.py) 生成正文、表格与插图。
- [分层误差](figures/01_attention.png) · [载荷](figures/02_storage.png) · [读取耗时比](figures/03_time.png) · [服务时延变化](figures/04_service.png) · [全层存储与解码](figures/05_prefix.png) · [分长度选块对照](figures/06_blocks.png)

## 复算

使用 Python 3.11 或更高版本。现场复算用 `demo.py`，只需要当前目录树中的实验数据。完整分析默认使用包含 `edd592a` 的 Git 克隆，无需模型、GPU 或 PyTorch。以下命令从仓库根目录执行，输出与归档表格分开。

```bash
python report5/analysis/demo.py
python report5/analysis/analyze.py --out report5/recheck-tables
python report5/analysis/retrieval.py --out report5/recheck-tables
```

展示版精简了 `cli.py` 与 `kv_cases.py`。分析脚本先核对输入中的源码。如果这两个驱动已变化，脚本通过 Git 只读提取 `edd592a` 中的对应文件，并对照归档环境记录。量化实现仍直接核对输入文件。新生成的 `checks.json` 用 `review.source_origins` 记录核对来源，`input_sha256` 记录实际读取的输入文件。

若使用浅克隆或只下载了展示版 ZIP，单层和服务分析请直接读取 [固定提交的 GitHub ZIP](https://github.com/Highsun/KV-Cache-Quantization/archive/edd592a5565d1bd99045e8daf7009350f9c22c08.zip)。将下载的仓库快照命名为 `source.zip`，放在 `report5/` 的同级目录，从该目录运行。

```bash
python report5/analysis/analyze.py --source source.zip --out report5/recheck-tables
python report5/analysis/demo.py --source source.zip
```

实验四、五的原始记录在 [9abe974 快照](https://github.com/Highsun/KV-Cache-Quantization/archive/9abe97443a84f271914b3f0d8f1b862255be89c2.zip) 中。用 ZIP 复算时，将这份快照命名为 `dec24.zip`，执行 `python report5/analysis/retrieval.py --source dec24.zip --out report5/recheck-tables`。旧版 `source.zip` 不含这两轮数据。

`--source` 同样接受实际仓库路径或任意文件名的 GitHub ZIP。分析脚本默认重建 `report5/tables/` 中的同名结果，可以用 `--out` 指定临时表格目录。下游作图和排版默认读取 `report5/tables/`。

演示应得到 4096 Token 第 35 层 E4M3FN 逐头 Attention 相对 L2 为 5.61770515%。同长度 BF16 与 FP8 服务的 TPOT 中位数分别为 9.560103 和 9.265408 ms/Token，变化为 −3.0825%。

加测每题跑 8 个方案。按注意力选块的平均 KL 比随机选块低 55.15%，逐题有 25/36 更低，两者都命中 14/36。预测文本按首个独立六位码重新判分。仓库没有完整的逐位置预测分布，KL、NLL 和首选一致数使用原始记录中的逐题值。基础轮以 FP32 计算对数概率，加测以 FP64 计算，分开汇总。

## 重建图表与报告

建议使用独立 Python 环境。从仓库根目录运行下列命令。若沿用已核对的表格，可以跳过两条分析命令。

```bash
python -m pip install -r report5/requirements.txt
python report5/analysis/analyze.py
python report5/analysis/retrieval.py
python report5/analysis/figures.py
python report5/analysis/report.py
```

只改提案时，编辑 [Proposal.md](Proposal.md)，保留前九段的中英文题名、署名、单位、摘要和关键词结构，段落之间留空行。三列表格前保留中英文表题。从仓库根目录运行 `python report5/analysis/report.py --proposal-only` 即可更新 [Proposal.pdf](Proposal.pdf) 和 [Proposal.docx](Proposal.docx)，不会覆盖三版报告。

插图使用微软雅黑及粗体，可用 `KV_FONT` 和 `KV_BOLD` 指定字体文件。报告与提案默认读取 Windows 的宋体、黑体、楷体和 Times New Roman 常规及粗体，对应变量为 `KV_SONG`、`KV_HEI`、`KV_KAI`、`KV_TR` 和 `KV_TB`。换字体可能影响行宽与分页。

作图脚本用 Poppler 的 `pdftoppm` 生成 260 dpi PNG。没有它时仅更新矢量图。Word 和 Markdown 使用 PNG，改图时请确保同步更新。重建会覆盖报告的 PDF、Word 和 Markdown 以及提案的 PDF 和 Word。提案 Markdown 不会被覆盖。需要保留手工编辑时请另存一份。要同步修改三版报告，请编辑 `report.py` 中的 `manuscript()`。文字对应本次数据，换数据后应重新核实结论。

## 从哪一条记录算起

| 证据 | 项目内位置 | 用法 |
| --- | --- | --- |
| 本地正式数据 | `results/member2_1215/01-local.json`、`01-local-e5m2.json` | 各用同一文件的 BF16 基线。校验 seed、输入、形状、限值和每阶段三个不同轮号 |
| 试跑 | `results/member2_1215/01-smoke.json` | 只说明正确性及排期，未进入正式统计 |
| 服务配对 | `results/service-run-dv6hinpb/` | 对照两份 .sh、.log 和 .json，逐字节核对 input.json，逐轮核对 prompt ID、APC 和实际计算 Token |
| 失败记录 | `results/service-run-fcb8z8h3/fp8.log` 中搜索 `CUDA compiler` | 预填充编译失败，未配对的 BF16 结果也排除 |
| 全层与选块 | [基础轮](../results/member6_1224/basic/records.jsonl) 和[加测](../results/member6_1224/dense/records.jsonl) | 按题集、T、case 和 mode 配对，核对 36 层、8 步、前缀字节数、预测文本与两份 summary.csv |
| 独立复核 | `review4/` | 读取 CPU 测试、三头算例、449 条历史核对记录（443 个不同检查项），使用 errors.csv 和 service_rounds.csv 交叉检查独立计算结果 |
| 本组实现及教师驱动 | `src/inference_labs/` | 核对 lab01_quant.py、kv_cases.py、cli.py 的 SHA-256 与 2 号环境记录 |

日志按 Python 文本分行，终端进度条中含回车符。在 GitHub 可搜索 `GPU KV cache size:` 和 `CUDA compiler and CUDA toolkit headers are incompatible` 定位容量及报错。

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
| [retrieval.csv](tables/retrieval.csv) | 64 | 两轮各 8 方案 × 3 种长度及合计。前缀以 B 计，时延按长度取中位数和范围，KL 和 NLL 为每答案位置的平均值（nat） |
| [block_pairs.csv](tables/block_pairs.csv) | 12 | 加测按长度及合计，将注意力选块分别与最近、随机和纯 E4M3FN 逐头配对。lower 表示注意力方案 KL 较小的题数 |
| [checks.json](tables/checks.json) | 不适用 | 输入哈希、试跑、相对误差改善次数、服务容量、测试及复核计数 |

FP8 的 `decode_then_attention` 对照 BF16 的 `attention`。仅读取阶段的部分码值在计时外翻转符号，正确性使用原始张量。比值按全精度计算。时延在同一输入上重复三轮，无法估计不同用户输入间的差异。服务 Scale 为默认标量 1.0 的判断来自配置和文档推断，未直接记录运行时数值。

## 参考与复跑

- 课程规范见 [实验 01](../topics/01-kv-quantization.md) 和 [复现手册](../workflow.md)。工程原始测量环境及指令见 [2 号说明](../results/member2_1215/README.md)、[3 号说明](../docs/3号-vLLM对照.md) 与 [4 号复现说明](../review4/复现说明.md)。
- [vLLM 0.32.0 的量化 KV Cache 文档](https://docs.vllm.ai/en/v0.32.0/features/quantization/quantized_kvcache/) 与 [Triton 读取路径](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/attention/ops/triton_unified_attention.py#L1118-L1123) 说明了默认缩放及后端行为。
- 5 号完成离线统计与交叉核对，未重新租用或运行 GPU。模型权重未独立验哈希。若重新测量，请为两组服务及本地实验使用新的结果路径，保留本次归档。
