# FP8 量化实现说明文档

实验 01 · KV Cache 量化　|　1 号实验组交接　|　2026 年 12 月 13 日

**可交接版本为 [`f41013d`](https://github.com/Highsun/KV-Cache-Quantization/commit/f41013db6619dd7e5698cf2eb19aac9d8fc2b291)。** 本组已实现 FP8 量化与反量化，CPU 公开测试 4 项全部通过。RTX 4090 D 上，两个 FP8 格式与两种缩放粒度的 4 个组合均通过第 0 层、64 Token 的正确性检查。正式矩阵和 vLLM 服务对照待测。

| 接手人 | 先看哪里 | 下一步交给谁 |
|---|---|---|
| 2 号 · GPU 测量 | [运行环境与正式矩阵](#gpu-run) | 将正式 JSON、命令和环境记录交给 3、4、5 号。 |
| 3 号 · vLLM 对照 | [复用同一批请求](#service) | 将两组服务 JSON、启动配置和日志交给 4、5 号。 |
| 4 号 · 独立复核 | [手算与边界](#checks)、[原始数据复算](#evidence) | 将测试预期、实测结果和独立复算记录交给 5 号，向 1 号反馈实现问题。 |
| 5 号 · 报告与作图 | [实现说明](#implementation)、[统计口径](#analysis) | 用正式数据制作存储与阶段耗时表、误差图，并给 6 号提供可复算的发现。 |
| 6 号 · 展示 | [三 Head 算例](#checks) | 用小值舍入的例子讲解 Scale，再从正式 JSON 现场复算一项 GPU 结果。 |

<a id="implementation"></a>

## 1. 我完成了什么

我补全了 [lab01_quant.py](../src/inference_labs/lab01_quant.py) 中的 `quantize` 和 `dequantize`。运行实验 01 时，[教师驱动](../src/inference_labs/kv_cases.py) 会依次调用这两个函数。模型加载、真实张量提取、注意力参考计算、计时和 JSON 写入均由课程工程提供。接手同学直接使用 `python -m inference_labs 01` 入口即可。

教师驱动从 Qwen3-4B 的指定层提取 Q、K、V，保留原始 BF16 数据作为参考。K 和 V **分别量化，各自计算 Scale**。每次输入一个 `[Hkv, T, D]` 张量，三个维度依次表示 KV 头数、Token 数和每头维度。Qwen3-4B 有 8 个 KV 头，每头 128 维。驱动用相同的 Q 和因果掩码计算恢复后的 Attention 输出，再与参考结果比较。

### 写入与读取

`quantize(x, granularity, fp8_dtype)` 返回 `QuantizedKV(codes, scale)`。`codes` 与输入同形状、同设备，每个元素实际占 1 字节。`scale` 是同设备的 FP32 张量，保存恢复原幅度所需的倍率。

| `granularity` | 求绝对值最大值的范围 | 单个 K 或 V 的 Scale 形状 | 单层 K 和 V 的 Scale 合计 |
|---|---|---|---:|
| `"tensor"` | 整个张量共用一个峰值 | 标量 `()` | 2 个，共 8 B |
| `"head"` | 每个头沿 `T, D` 两维独立求峰值 | `[Hkv, 1, 1]` | 16 个，共 64 B |

1. 将输入转为 FP32，按粒度求峰值 `a = max(abs(x))`。用 `torch.finfo(fp8_dtype).max` 读取最大有限值 `M`。E4M3FN 的 `M` 为 448，E5M2 为 57,344。
2. 全零组取 `scale = 1`。非零组取 `scale = max(a / M, torch.finfo(torch.float32).tiny)`，用 FP32 最小正正规数保护除数。
3. 计算 `x / scale`，裁剪至 `[-M, M]`，再转换为指定的真实 FP8 类型。类型转换完成舍入，极小的非零数可能变为零。
4. `dequantize(storage, output_dtype)` 把码值转回 FP32，乘以 Scale，再转成要求的输出类型。每次都读取传入的码值，原始载荷可重复使用。

错误维度、空输入、非有限值、未知粒度或格式会触发 `ValueError`。反量化还会核对码值类型、设备、Scale 的形状、正值和有限性。逐 Head 的两个单例维度保证每个倍率应用于对应头的所有 Token 和特征。

<a id="evidence"></a>

## 2. 已完成的验证与原始数据

**CPU 公开测试**在 macOS 的 `ai` 环境完成，使用 Python 3.12.14、PyTorch 2.14.0 和临时安装的 pytest 9.2.0，输出为 `4 passed in 3.65s`。覆盖两种格式的真实 FP8 存储、两种粒度、零头还原、无穷值拒绝和全 10 输入的恢复误差。

**GPU 短试跑**使用 NVIDIA GeForce RTX 4090 D、驱动 595.71.05、CUDA 12.8、Python 3.12.3、PyTorch 2.8.0+cu128 和 Transformers 4.57.3。模型权重为 BF16，注意力后端为 SDPA。两个格式使用相同的输入 ID，种子 42，长度 64，第 0 层，末尾 4 个 Query，每阶段测量 1 轮。Q 形状为 `[32, 4, 128]`，K、V 均为 `[8, 64, 128]`。

| 格式 | 粒度 | K 相对 L2 | V 相对 L2 | Attention 相对 L2 | 单层 K+V 存储 | 验收 |
|---|---|---:|---:|---:|---:|---|
| BF16 | 参考 | — | — | — | 262,144 B | 基线 |
| E4M3FN | tensor | 2.4635% | 2.6346% | 3.3625% | 131,080 B | 通过 |
| E4M3FN | head | 2.4188% | 2.6337% | 3.3710% | 131,136 B | 通过 |
| E5M2 | tensor | 4.9600% | 5.2732% | 6.4952% | 131,080 B | 通过 |
| E5M2 | head | 4.8551% | 5.2249% | 6.9117% | 131,136 B | 通过 |

在这次输入上，逐 Head 使两种格式的 K、V 误差都略有下降，Attention 误差却略有上升。正式实验要在各层和长度上分别检查这个现象。短试跑仅用于正确性验收，性能结论使用正式矩阵。

### 从哪里读取结果

两份原始文件名为 `01-smoke-float8_e4m3fn.json` 和 `01-smoke-float8_e5m2.json`。交接时它们存放在以下位置，GitHub 的代码快照中未收录这两份数据。

- 原 AutoDL 实例的目录为 `/root/autodl-tmp/KV-Cache-Quantization/results/`。
- 1 号本机备份位于与 `inference-student/` 同级的 `results/01-smoke-f41013d/`。使用新机器的同学可向 1 号索取原始文件，或按下节命令生成自己的复跑记录。

**复算示例。** 打开 E4M3FN 文件，在 `cases` 中按 `id` 找到 `64-layer-0-tensor`，读取 `error_norms.k_rel_l2`。按 `diff_norm / max(reference_norm, 1e-12)` 计算，得到 `98.65753936767578 / 4004.792236328125 ≈ 0.02463487`，即表中的 **2.4635%**。4 号可在正式文件中另选一个条件，记录文件名、条件 ID、原始分子分母和复算结果。

存储也能直接复算。K 和 V 共 `2 × 8 × 64 × 128 = 131,072` 个元素。BF16 每个元素 2 B，FP8 每个元素 1 B。逐张量额外存 8 B，逐 Head 额外存 64 B，对应空间节省率分别为 **49.9969%** 和 **49.9756%**。

<a id="gpu-run"></a>

## 3. 2 号如何接手 GPU 测量

### 准备环境

复用原 AutoDL 实例时，在同一个 Bash 终端执行下列命令。服务器上的代码由提交 `f41013d` 导出，目录中只有工程文件。需要使用后续 Git 提交时，请在另一个目录克隆仓库，保留原试跑文件。

```bash
cd /root/autodl-tmp/KV-Cache-Quantization
source /root/autodl-tmp/kv01-env/bin/activate
export PYTHONPATH="$PWD/src"
MODEL=/root/autodl-tmp/models/qwen3-4b
REV=1cfa9a7208912126459214e8b04321603b3df60c
```

换用新机器时，先进入带 CUDA 版 PyTorch 的 Python 3.11 或更高版本环境，按 [AutoDL 配置参考](../autodl-setup.md) 准备模型。下面的命令用于新工作目录，已有相同快照时将 `MODEL` 指向现有路径即可。

```bash
git clone https://github.com/Highsun/KV-Cache-Quantization.git
cd KV-Cache-Quantization
git rev-parse HEAD
python -m pip install -e ".[dev,models]"
MODEL=/root/autodl-tmp/models/qwen3-4b
REV=1cfa9a7208912126459214e8b04321603b3df60c
hf download Qwen/Qwen3-4B --revision "$REV" --local-dir "$MODEL"
```

`--model` 指定实际加载目录，`--model-revision` 用于记录版本。正式测量前核对两者，并保存实际代码提交号。下列每组命令都从工程根目录执行，`--output` 需要全新路径。重跑时更换文件名，并保留失败样本。

### 复跑短例

换机器、换环境或修改量化实现后，先按原参数复核两个格式。

```bash
for fmt in float8_e4m3fn float8_e5m2
do
  python -m inference_labs 01 --model "$MODEL" --model-revision "$REV" \
    --smoke --repeats 1 --layers 0 --seed 42 --queries 4 --fp8 "$fmt" \
    --output "results/01-recheck-$fmt.json"
done
```

核对 `schema_version=2`、`status=completed`、`config.fp8` 和实际 GPU。每个长度与层号应有 `bf16`、`tensor`、`head` 三条记录。后两条均须满足 `correct=true`，下表为 `fp8_rel_l2_limits` 记录的原始小数上限。

| 格式 | `k_rel_l2` | `v_rel_l2` | `attention_rel_l2` |
|---|---:|---:|---:|
| E4M3FN | 0.10 | 0.10 | 0.50 |
| E5M2 | 0.20 | 0.20 | 0.50 |

### 正式测量

先完成默认 E4M3FN 矩阵，再用相同种子和配置核验 E5M2。每次命令只选择一种 FP8 格式，驱动自动运行 BF16 与两种 Scale 粒度。每份完整结果应有 **3 种长度 × 3 层 × 3 条路径 = 27 个条件**，每个通过校验的阶段至少 3 轮。

```bash
python -m inference_labs 01 --model "$MODEL" --model-revision "$REV" \
  --layers 0 18 35 --queries 4 --seed 42 --repeats 3 \
  --fp8 float8_e4m3fn --output results/01-local.json

python -m inference_labs 01 --model "$MODEL" --model-revision "$REV" \
  --layers 0 18 35 --queries 4 --seed 42 --repeats 3 \
  --fp8 float8_e5m2 --output results/01-local-e5m2.json
```

正式长度由驱动设为 512、2048、4096 Token。核对 `requests` 中的输入 ID、各条件的 `length`、`layer` 和实际形状。超限条件会保留误差并跳过计时。若遇到 `correct=false`、误差为 `null` 或执行异常，请把**原始 JSON、运行命令、代码版本、条件 ID 和报错**发给 1 号，修复后按原条件复测。

<a id="service"></a>

## 4. 3 号如何复用同一批请求

向 2 号取得正式的 `results/01-local.json`，核对 `config.smoke=false` 以及三种输入长度。服务采集器读取其中的 `requests`。vLLM 使用自己的量化缓存后端，本组的两个 Python 函数用于第 3 节的本地算子实验。

1. 本地 GPU 测量结束后，终端 A 使用独立的 vLLM 0.32.0 环境，按 [课程启动配置](../README.md#vllm-参考对照) 启动服务。将模型路径替换为实际快照路径，固定 4 GiB 缓存池、块大小 16、最大长度 4608，关闭前缀缓存。先使用 `--kv-cache-dtype auto`。
2. 终端 B 进入第 3 节的工程和 PyTorch 环境，待服务就绪后执行 BF16 采集。

```bash
python -m inference_labs serve --inputs results/01-local.json \
  --tokens 64 --repeats 3 --apc off --label bf16 --output results/01-vllm-bf16.json
```

3. 终端 A 停止第一组服务，将 `--kv-cache-dtype` 改成后端支持的 FP8 格式（如 `fp8_e4m3`），重启并确认就绪。终端 B 使用同一份输入采集第二组。

```bash
python -m inference_labs serve --inputs results/01-local.json \
  --tokens 64 --repeats 3 --apc off --label fp8 --output results/01-vllm-fp8.json
```

保存两组启动命令、日志、GPU KV Token 容量、实际注意力后端和 Scale 来源。若后端同时改变，报告要说明它对延迟归因的影响。两组均核对 `cases[].samples[].request.prompt_token_ids`，再比较首 Token 延迟 `ttft_ms` 和首批输出后的每 Token 延迟 `tpot_ms`。

<a id="checks"></a>

## 5. 4 号如何独立检查，6 号如何演示

在安装了 PyTorch 和 pytest 的环境中，从工程根目录显式选择 [实验 01 公开测试](../tests/student/test_lab01.py)。默认 pytest 配置会排除学生测试，检查结果时确认选中了 4 个用例。

```bash
PYTHONPATH=src python -m pytest -m student -q -rs tests/student/test_lab01.py
```

**三 Head 手算。** 公开测试的单个张量形状为 `[3, 2, 2]`，三个头的绝对峰值依次为 0、0.0002、60。选 E4M3FN，跟踪第二个头中的 `0.0001`。

| 粒度 | 该元素使用的 Scale | 缩放后的数 | FP8 码值 | 恢复值 |
|---|---|---:|---:|---:|
| tensor | `60 / 448` | 约 0.000747 | 0 | 0 |
| head | `0.0002 / 448` | 224 | 224 | 约 0.0001 |

E4M3FN 的最小正非零值为 `2⁻⁹`。逐张量时，这个数缩放后小于 `2⁻¹⁰`，按最近值舍入为零。逐 Head 时，小幅值的头有了独立倍率。全零头在两种粒度下都应精确还原。这个小张量有 12 个码值，逐张量总计 16 B，逐 Head 总计 24 B，适合说明 Scale 在小样本中的占比。[FP8 格式与舍入规则](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1#page=13)

自选边界建议检查空张量、NaN、错误格式或粒度、非正 Scale、错误广播和重复读取。特意令 `Hkv = D`，传入形状为 `[Hkv]` 的 Scale，预期抛出 `ValueError`。再检查反量化前后原载荷逐元素一致。观察下溢时，统计原来非零而码值为零的元素占原非零元素的比例。观察裁剪时，统计裁剪前 `abs(x / scale) > M` 的元素占全部元素的比例。

<a id="analysis"></a>

## 6. 5 号如何统计和解释结果

按 `config.fp8`、`length`、`layer`、`variant` 分组。各格式都有自己的 BF16 基线。误差按条件记录一次，耗时按阶段逐轮记录。统计时剔除预热，报告有效样本数、中位数和范围，列出失败或未验收的条件。

| 要回答的问题 | 取数与计算方式 |
|---|---|
| 压缩省了多少空间？ | 同层同长度计算 `1 - FP8.stored_bytes / BF16.stored_bytes`。FP8 已包含 K、V 的 Scale。 |
| 粒度如何影响精度？ | 在同一输入、层和格式下逐项比较 K、V、Attention 相对 L2，至少绘制一张误差图。 |
| 完整读取是否加速？ | 比较 BF16 的 `attention` 与 FP8 的 `decode_then_attention`。`encode` 和 `decode` 分别列出写入、反量化成本。`cached_bf16_attention` 代表已有恢复副本时的缓存命中。 |
| 运行时新增分配有多大？ | 每轮取 `peak_allocated_bytes - allocated_before_bytes`，其中包含返回张量。CUDA Event 时间 `cuda_ms` 和同步墙钟时间 `wall_ms` 分列。 |
| 服务能多存多少 Token，延迟如何变化？ | 用启动日志比较固定池容量，用服务 JSON 比较 TTFT 和 TPOT。保留本地算子和 HTTP 服务各自的基线。 |

正确性检查使用同一组原始 Q/K/V。读取计时前，驱动会独立翻转部分 FP8 码值的符号，因此时延对照的口径是**相同张量形状、相同 Query 下的读取路径耗时**。如需解释 Head 间峰值差异与误差的关系，需另行记录各头峰值，当前 JSON 提供的是整张量误差。

课程依据见 [实验 01 题页](../topics/01-kv-quantization.md)、[复现与提交手册](../workflow.md) 和 [命令行入口](../src/inference_labs/cli.py)。
