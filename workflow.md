# 实验 01 复现与测量手册

[实验契约](topics/01-kv-quantization.md) · [提案与测量计划](report5/Proposal.md) · [报告](report5/Report.md) · [复核记录](review4/复现说明.md)

已有结果可以直接在 CPU 上复算。重新测量需要独占 GPU，使用新的输出目录，将原始归档与新测量分开。以下命令均从仓库根目录执行。

## 1. 从原始结果复算

```bash
python report5/analysis/demo.py
python audit_service01.py
python review4/audit.py
python report5/analysis/analyze.py --out report5/recheck-tables
```

前两条输出到终端。独立复核在 `review4/recheck-*` 下新建目录。最后一条重建统计表，完整核对历史驱动需要包含提交 `edd592a` 的 Git 历史，使用 ZIP 时按[报告说明](report5/README.md)指定原始快照。

[本地原始数据](results/member2_1215/)的 `01-local.json` 中，找到 `4096-layer-35-head`，取 `error_norms.attention_rel_l2`。用 `diff_norm / max(reference_norm, 1e-12)` 计算，结果为 9.422718 ÷ 167.732513 ≈ 5.617705%。

[正式服务数据](results/service-run-dv6hinpb/)的 `fp8.json` 中，取 `cases[2].samples[1].request`。TPOT 按首末包时间差除以首批之后的输出数计算，即 (901.303157 − 317.582443) ÷ (64 − 1) ≈ 9.265408 ms/Token。若所有 Token 都在首包，TPOT 记为 `null`。

## 2. 验证量化实现

按 [安装说明](README.md#安装与测试)准备 PyTorch 和 pytest。三头算例分别包含全零、约 1e-4 的小值和几十量级的大值。检查零头精确还原、缩放维度、真实 FP8 载荷，以及变零与显式裁剪的比例。

```bash
python -m pytest -m student tests/student/test_lab01.py review4/test_boundaries.py
python review4/three_heads.py
```

## 3. 本地 GPU 测量

按 [AutoDL 配置](autodl-setup.md)准备模型。下列 Bash 命令在同一个终端执行。每次创建新目录，先单独执行试跑。

```bash
MODEL=/root/autodl-tmp/models/qwen3-4b
REV=1cfa9a7208912126459214e8b04321603b3df60c
OUT=$(mktemp -d results/recheck-XXXXXXXX)
python -m inference_labs 01 --model "$MODEL" --model-revision "$REV" \
  --smoke --repeats 1 --seed 42 --output "$OUT/01-smoke.json"
```

确认真实设备、64 Token、第 0 层和三个变体。检查 `schema_version=2`、`status=completed` 以及两个 FP8 条件的 `correct=true`，再测正式矩阵。

```bash
python -m inference_labs 01 --model "$MODEL" --model-revision "$REV" \
  --layers 0 18 35 --queries 4 --seed 42 --repeats 3 \
  --fp8 float8_e4m3fn --output "$OUT/01-local.json"
python -m inference_labs 01 --model "$MODEL" --model-revision "$REV" \
  --layers 0 18 35 --queries 4 --seed 42 --repeats 3 \
  --fp8 float8_e5m2 --output "$OUT/01-local-e5m2.json"
```

每个文件应有 3 种长度 × 3 层 × 3 条路径，共 27 个条件。核对输入、实际形状、误差和重复编号。保留超限条件与失败日志，统计时排除未通过校验的计时。存储字节包含 Scale，新增分配峰值包含返回张量。按阶段分别统计 CUDA Event 和同步墙钟的中位数、范围。

## 4. vLLM 对照

退出本地模型进程。在独立服务环境安装 vLLM 0.32.0 和 Ninja，客户端继续使用本地实验环境。将下列路径替换为实际服务环境的可执行文件。保持上一步的 MODEL 和 OUT 变量。如只复跑服务，可将 OUT 设为 `results/member2_1215`，脚本会另建目录保存服务输出。

```bash
VLLM=/root/autodl-tmp/kv01-vllm/bin/vllm
python service01.py plan --model "$MODEL" --vllm "$VLLM" --input "$OUT/01-local.json"
python service01.py run --model "$MODEL" --vllm "$VLLM" --input "$OUT/01-local.json"
```

默认按题页先测 BF16，再测 FP8。若要重现历史顺序，在两条命令末尾加 `--fp8-first`。服务端必须保持端口 8000 独占。每种长度预热一次，每组正式测量三轮。把脚本打印的目录传给 `audit_service01.py --folder`，同时用 `--input` 指定同一份本地 JSON。

核对服务器日志中的后端和缓存容量，逐轮核对输入 ID、输出数量和首批大小。累计指标在同一进程和测量窗口内求差，实时显存使用率不能当作累计量。归档中 [FlashInfer 编译失败的一组](results/service-run-fcb8z8h3/)缺少完整配对，单独保留。
