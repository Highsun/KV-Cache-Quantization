# Qwen3-4B 键值缓存的 FP8 量化实验方案

算法分析与设计课程实验 01 项目组

（北京大学， 北京  100871）

摘　要　FP8 可将键值缓存的存储量减少近一半，解码时还原缓存却需要额外时间。我们拟在 Qwen3-4B 上测量注意力误差、服务容量和生成时延，并通过检索任务考察量化对答案的影响。

关键词　键值缓存，FP8 量化，注意力机制，混合精度

Experimental Design for FP8 Quantization of the KV Cache in Qwen3-4B

Algorithm Analysis and Design Project Team, Peking University, Beijing 100871, China

Abstract   FP8 nearly halves KV cache storage, but decoding may incur extra conversion costs. We will evaluate attention error, serving capacity, latency and retrieval accuracy in Qwen3-4B.

Key words   KV cache, FP8 quantization, attention, mixed precision

## 1　研究问题与实验设计

两个注意力头的峰值分别为 60 和 0.0002 时，若共用一个 E4M3FN 缩放因子，第二个头中的 0.0001 会舍入为零。逐头缩放能保留该值，能否降低注意力输出的相对 L2 误差仍需检验。E4M3FN 比 E5M2 多一位尾数，预计误差更小。按层号、长度和缩放粒度配对，共比较 18 组。

在 RTX 4090 D 上以 BF16 加载模型。种子固定为 42，每种长度生成一条输入，供单层与服务实验共用。单层采用本组实现，服务采用 vLLM，各自与对应的 BF16 基线比较。

表 1　实验条件与测量指标

Table 1   Experimental settings and measurements

| 环节 | 对照条件 | 记录与重复次数 |
| --- | --- | --- |
| CPU 验证 | 全零、小值、大值三个头，两种格式，逐张量及逐头缩放 | 核对缩放因子、变零及裁剪数 |
| GPU 试跑 | E4M3FN，64 Token，第 0 层末尾 4 个查询 | 试跑 1 轮，仅验证正确性 |
| 单层测量 | 512、2048、4096 Token，第 0、18、35 层 | 各阶段预热 3 轮，测 3 轮取中位数 |
| vLLM 服务 | 固定 4 GiB，BF16 与 FP8 E4M3，串行生成 64 Token | 每条输入预热 1 轮，再测 3 轮 |

单层分别测量写入、还原、完整读取和复用副本的耗时，记录 GPU 时间、同步墙钟时间与显存峰值。服务端每块存 16 个 Token，最大序列长度为 4608，关闭前缀缓存。预计容量翻倍，首个 Token 时延（TTFT）和后续每个 Token 的平均时延（TPOT）则按输入长度分别比较。

## 2　验收标准与资源安排

E4M3FN 和 E5M2 的 K、V 相对 L2 误差上限分别为 10% 和 20%，注意力输出均为 50%。若出现非有限值或误差超限，保留记录并排除计时。编译失败或显存不足时保存日志，调整后两组重测。

短试跑共用 6.67 秒。按单项 0.08934 秒估算，54 个条件各测 3 轮约需 14.5 秒，未计模型加载及长输入的影响。15 至 20 个 GPU 小时优先用于正式测量、服务启动与重试。

## 3　分工与补充实验

1 号实现量化，2 号测单层，3 号测服务，4 号独立测试与复算，5 号分析数据并撰写报告，6 号负责加测和展示。补充实验在 36 层上比较 8 种缓存方案。混合精度下，四分之一的块保留 BF16。我们将分别保留最近的块、随机块或注意力得分最高的块，比较平均 KL 散度和六位码检索命中率。
