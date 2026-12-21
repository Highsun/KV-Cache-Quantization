# FP8 量化实现说明文档

实验 01 · KV Cache 量化 · 1 号实现与复现说明

本组已完成 [FP8 实现](../src/inference_labs/lab01_quant.py)、两种格式的正式测量、vLLM 服务对照和独立复核。算法首次提交见 [`f41013d`](https://github.com/Highsun/KV-Cache-Quantization/commit/f41013db6619dd7e5698cf2eb19aac9d8fc2b291)。展示版保留实验 01 的量化函数、接口和计时方法。

| 分工 | 本文入口 | 项目材料 |
| --- | --- | --- |
| 1 号 · 量化 | [实现说明](#implementation) | [函数契约](../topics/01-kv-quantization.md) |
| 2 号 · GPU 测量 | [正式矩阵](#gpu-run) | [环境与原始 JSON](../results/member2_1215/) |
| 3 号 · vLLM | [请求与配置](#service) | [启动日志与服务数据](../results/service-run-dv6hinpb/) |
| 4 号 · 独立复核 | [手算与边界](#checks) | [复算记录](../review4/recalculation.md) |
| 5 号 · 报告 | [统计口径](#analysis) | [实验报告](../report5/Report.pdf) |
| 6 号 · 展示 | [三 Head 算例](#checks) | [现场复算脚本](../report5/analysis/demo.py) |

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

**CPU 测试**覆盖 4 项公开契约和 18 项自选边界。[测试日志](../review4/tests.log)记录 22 项通过，[三头算例](../review4/three_heads.json)列出各元素的码值、恢复值和误差。

**GPU 试跑**以 2 号的 [01-smoke.json](../results/member2_1215/01-smoke.json) 为依据。RTX 4090 D 上使用 64 Token、第 0 层、末 4 个 Query，逐张量与逐头的 Attention 相对 L2 分别为 3.3625% 和 3.3710%。该记录只用于检查正确性。

<a id="gpu-run"></a>

## 3. 本地正式矩阵

在 [E4M3FN](../results/member2_1215/01-local.json) 和 [E5M2](../results/member2_1215/01-local-e5m2.json) 中，每份文件含 512、2048、4096 Token × 层 0、18、35 × BF16、逐张量、逐头共 27 个条件。每阶段正式计时 3 轮。两份文件共 36 个 FP8 条件，三项相对 L2 均在课程上限内。

| 格式 | 最大 K 误差 | 最大 V 误差 | 最大 Attention 误差 | K/V 上限 | Attention 上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E4M3FN | 2.715% | 2.705% | 6.763% | 10% | 50% |
| E5M2 | 5.436% | 5.377% | 17.050% | 20% | 50% |

各列独立取最大值。复算时按条件 ID 读取 `error_norms`，用 `diff_norm / max(reference_norm, 1e-12)` 得到相对 L2。例如 E4M3FN 的 `4096-layer-35-head` 条件下，Attention 误差为 9.422718 ÷ 167.732513 ≈ 5.617705%。另见[环境与测量命令](../workflow.md)。

<a id="service"></a>

## 4. 服务对照如何复用同一批请求

[服务输入](../results/service-run-dv6hinpb/input.json)来自 2 号 E4M3FN 正式文件。采集器读取 `requests`，在同一长度下逐项核对 `prompt_token_ids`。两组独立启动 vLLM，固定 4 GiB 缓存池、块长 16、最大长度 4608，关闭前缀缓存。两组均采用 TRITON_ATTN，服务端使用 vLLM 自己的量化路径。

归档运行顺序为 FP8 → BF16，新测量默认按题页使用 BF16 → FP8。查看[服务对照说明](3号-vLLM对照.md)核对环境、时延和 Scale 来源。首次默认后端编译失败的一组单独保留，不参与配对。

<a id="checks"></a>

## 5. 4 号如何独立检查，6 号如何演示

在安装了 PyTorch 和 pytest 的环境中，从工程根目录显式选择 [实验 01 公开测试](../tests/student/test_lab01.py)。下列命令单独选取 4 项公开测试。直接运行 `python -m pytest` 还会收集自选边界测试与结果文件测试。

```bash
PYTHONPATH=src python -m pytest -m student -q -rs tests/student/test_lab01.py
```

**三 Head 手算。** 公开测试的单个张量形状为 `[3, 2, 2]`，三个头的绝对峰值依次为 0、0.0002、60。选 E4M3FN，跟踪第二个头中的 `0.0001`。

| 粒度 | 该元素使用的 Scale | 缩放后的数 | FP8 码值 | 恢复值 |
|---|---|---:|---:|---:|
| tensor | `60 / 448` | 约 0.000747 | 0 | 0 |
| head | `0.0002 / 448` | 224 | 224 | 约 0.0001 |

E4M3FN 的最小正非零值为 `2⁻⁹`。逐张量时，这个数缩放后小于 `2⁻¹⁰`，按最近值舍入为零。逐 Head 时，小幅值的头有了独立倍率。全零头在两种粒度下都应精确还原。这个小张量有 12 个码值，逐张量总计 16 B，逐 Head 总计 24 B，适合说明 Scale 在小样本中的占比。[FP8 格式与舍入规则](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1#page=13)

[边界测试](../review4/test_boundaries.py)检查空张量、NaN、错误格式或粒度、非正 Scale、错误广播和重复读取。补充检查时还可令 `Hkv = D`，传入形状为 `[Hkv]` 的 Scale，预期抛出 `ValueError`。再检查反量化前后原载荷逐元素一致。观察下溢时，统计原来非零而码值为零的元素占原非零元素的比例。观察裁剪时，统计裁剪前 `abs(x / scale) > M` 的元素占全部元素的比例。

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
