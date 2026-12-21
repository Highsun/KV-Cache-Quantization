# 3 号 · Qwen3-4B 的 BF16 与 FP8 KV Cache 服务对照

2026 年 12 月 15 日，RTX 4090 D，vLLM 0.32.0。固定 4 GiB KV 缓存池后，FP8 E4M3 将服务报告的可缓存量从 **29,120 提高到 58,240 Token**。在 4096 Token 输入上，FP8 的首 Token 延迟中位数低 2.11%，后续每 Token 延迟中位数低 3.08%。512 Token 输入的首 Token 延迟则高 4.61%。

[正式数据与完整日志](../results/service-run-dv6hinpb/) · [18 轮明细 CSV](../results/service-run-dv6hinpb/rounds.csv) · [复算脚本](../audit_service01.py) · [服务脚本](../service01.py)

## 1. 服务容量与时延

| KV 类型 | GPU KV 容量（Token） | 每请求 4608 Token 时的容量倍率 | 日志位置 |
|---|---:|---:|---|
| BF16（auto） | 29,120 | 6.32× | [BF16 容量](../results/service-run-dv6hinpb/bf16.log#L40) |
| FP8 E4M3 | 58,240 | 12.64× | [FP8 容量](../results/service-run-dv6hinpb/fp8.log#L41) |

日志中的进度条包含回车符，查看器的行号可能不同。搜索 `GPU KV cache size:` 即可定位容量，搜索 `CUDA compiler and CUDA toolkit headers are incompatible` 即可定位失败原因。

容量比为 58,240 / 29,120 = 2。以 16 Token 为一块，分别可放 1,820 和 3,640 块。上表倍率取容量除以 4,608，表示缓存预算可覆盖的请求长度倍数。此次串行测量没有验证实际并发吞吐量。

各项均为 3 次正式请求的中位数。变化率按原始精度计算，公式为 (FP8 / BF16 − 1) × 100%，负值表示延迟降低。

| 输入 Token | BF16 TTFT (ms) | FP8 TTFT (ms) | 变化 | BF16 TPOT (ms/token) | FP8 TPOT (ms/token) | 变化 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 50.3018 | 52.6229 | +4.61% | 9.0591 | 9.0014 | −0.64% |
| 2048 | 153.3613 | 150.5455 | −1.84% | 9.2942 | 9.1575 | −1.47% |
| 4096 | 324.4232 | 317.5824 | −2.11% | 9.5601 | 9.2654 | −3.08% |

FP8 减少了每个缓存元素所占的字节数。服务时延还包含模型计算、调度、采样和流式传输。长输入下减少 KV 读取量可能有利于解码，但本次没有测量带宽或逐内核耗时。每条件只有三轮，且固定先 FP8 后 BF16，无法排除运行顺序和系统波动的影响。

## 2. 对照条件和实际后端

- 两组共用 [2 号 E4M3FN 正式结果](../results/member2_1215/01-local.json)。[输入副本](../results/service-run-dv6hinpb/input.json) 逐字节一致，SHA-256 为 `d355aad6d318a439d719d3a7c0f85ac2359053fdef4a952ed36a2725235d1281`。使用种子 42 生成的整数 Token 序列。服务各接收 3 条请求，无需按单层实验的层号或粒度重复。
- 模型为 Qwen3-4B，BF16 权重。记录的预期快照为 `1cfa9a7208912126459214e8b04321603b3df60c`。运行时加载本地目录，未独立校验权重哈希。驱动 580.105.08，Python 3.12.3，服务端 PyTorch 2.13.0+cu130，Triton 3.7.1。详见[环境记录](../results/service-run-dv6hinpb/environment.txt)。
- 两组各启一个服务，命令仅改变 KV 类型。固定 4,294,967,296 字节、块大小 16、最大长度 4608、TP=1，关闭前缀缓存和推测解码。实际后端均为 TRITON_ATTN，分别见 [BF16 日志](../results/service-run-dv6hinpb/bf16.log#L16) 和 [FP8 日志](../results/service-run-dv6hinpb/fp8.log#L17)。两者均设置 `VLLM_USE_FLASHINFER_SAMPLER=0`，可在日志中搜索该变量核对。
- 本机 HTTP 串行采集，temperature=0、ignore_eos=true。每个长度先完整预热一次，预热不计入统计。正式请求均生成 64 Token，首批均为 1 Token。18 轮回传输入 ID 与原输入逐一相同，APC 关闭，本地计算的输入 Token 数与提示长度一致。
- 比较同一长度、同一轮次的 64 个输出 ID，在 512、2048、4096 三种长度下，每轮分别有 12、41、0 个位置相同。自回归生成可能在早期分歧后持续偏离。该计数只能描述输出差异，不能用来评价语义质量或替代 2 号的 Attention 误差。

## 3. Scale 来源与实现差异

BF16 无需 FP8 Scale。[FP8 引擎配置](../results/service-run-dv6hinpb/fp8.log#L12) 记录了 `kv_cache_dtype=fp8_e4m3`、`quantization=None` 和 `quantization_config=None`。依据 vLLM 0.32.0 [默认值初始化](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/attention/attention.py#L133-L157)及[加载权重后的处理](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/attention/attention.py#L589-L601)，在这条无量化配置的路径下，K、V 使用框架默认的标量 **1.0**。这是配置和源码推断，原始日志没有逐层打印运行时 Scale。日志中的 Scale-out 是服务扩缩容接口，与 KV 量化无关。

[Triton 后端](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/attention/backends/triton_attn.py#L620-L686) 将 K/V 的缩放参数传给[统一注意力内核](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/attention/ops/triton_unified_attention.py#L1118-L1123)，读取 FP8 缓存时在注意力计算路径中处理数值转换和缩放。2 号实验调用组内函数显式反量化 K/V 后执行 SDPA。服务对照没有调用组内量化函数，也没有比较官方逐 Head 校准方案。服务端时延与单层算子时间应分别报告。

## 4. 独立复算

从仓库根目录执行以下命令。复核只需要 Python 3.11+ 标准库，无需模型或 GPU。第一条命令将逐轮数据输出到标准输出，校验信息输出到标准错误。第二条由实验脚本复核原汇总。

~~~bash
python audit_service01.py
python service01.py summary --folder results/service-run-dv6hinpb
~~~

以 [fp8.json](../results/service-run-dv6hinpb/fp8.json) 的 `cases[2].samples[1].request` 为例，4096 Token 第 2 轮的首包时间为 317.582443 ms，末包时间为 901.303157 ms。TTFT 取首包时间，TPOT = (901.303157 − 317.582443) / (64 − 1) ≈ 9.265408 ms/token。三轮 TPOT 为 9.275476、9.265408、9.261572，中位数取 9.265408。对照 [bf16.json](../results/service-run-dv6hinpb/bf16.json) 同长度三轮中位数 9.5601，变化约为 −3.08%。

## 5. GPU 复跑和故障记录

在独占 GPU 的 Linux 实例上，使用课程客户端环境 kv01-env 和独立服务环境 kv01-vllm。服务环境需安装 vLLM 0.32.0 和 Ninja。原实例的模型和环境路径已写入脚本，其他机器可通过 `--model`、`--vllm` 和 `--input` 指定实际路径。确保端口 8000 空闲。

~~~bash
cd /root/autodl-tmp/KV-Cache-Quantization
source /root/autodl-tmp/kv01-env/bin/activate
nvidia-smi
python service01.py plan
python service01.py run
~~~

展示版默认按课程要求先 BF16、后 FP8。要复现本报告先 FP8、后 BF16 的顺序，请分别使用 `python service01.py plan --fp8-first` 和 `python service01.py run --fp8-first`。原测量通过临时 Python 包装函数指定 Triton 和先后顺序，并在终端设置 PATH 及采样开关。每次运行创建新目录，原始 .sh 仅记录当时命令，包含绝对路径和已有的输出文件名，勿直接覆盖。新目录可用 `python audit_service01.py --folder results/新目录名` 复核。

| 过程 | 发现与处理 |
|---|---|
| 初次 BF16 启动 | 找不到 ninja。将独立服务环境 bin 放到 PATH 前端，确保编译子进程能找到工具。 |
| BF16 采样编译 | FlashInfer 采样模块报 CUDA 编译器与头文件不兼容，关闭 FlashInfer 采样器后 BF16 成功。前两次报错依据现场终端记录，未随本次备份取得完整日志。 |
| 默认后端的 FP8 启动 | [失败日志](../results/service-run-fcb8z8h3/fp8.log#L148) 显示 FlashInfer 的 FP8 预填充编译再次遇到头文件不兼容。该目录只有 BF16 完成，整目录排除在正式对照之外。 |
| 正式对照 | 两组统一指定 TRITON_ATTN，保留相同采样设置，重新测量 FP8 和 BF16。仅采用 service-run-dv6hinpb 中的配对结果。 |
