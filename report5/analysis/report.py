"""本次提交的排版源码。固定文字结论只适用于 README 指定的证据版本。"""
import argparse
import json
from retrieval import LABEL, HYBRID, VERSION
import re
from analyze import HOME, FILES, GRAINS, LENGTHS, COMMIT, FULL, HIT, check
from figures import GNAME, install_fonts, rows, pick

REPO="https://github.com/Highsun/KV-Cache-Quantization"
REF=REPO+"/tree/"+COMMIT
VLLM="https://docs.vllm.ai/en/v0.32.0/features/quantization/quantized_kvcache/"
CODE="https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/attention/ops/triton_unified_attention.py#L1118-L1123"
checkset=json.loads((HOME/"tables/checks.json").read_text(encoding="utf8"))
storage=rows("storage")
bylen=rows("stages_by_length")
stages=rows("stages")
services=rows("service_summary")
detail=rows("error_norms")
rounds=rows("service_rounds")


def proposal():
    """保留可编辑的 Proposal.md，用报告的排版器输出单页提案。"""
    from paper import Paper
    source = (HOME/"Proposal.md").read_text(encoding="utf8")
    blocks = re.split(r"\n[ \t]*\n+", source.strip())
    check(len(blocks) >= 10 and blocks[0].startswith("# "), "提案标题和中英文摘要")
    doc = Paper(HOME, blocks[0][2:], blocks[1], proposal=True)
    kinds = ("title", "author", "aff", "abstract", "kw", "etitle", "aff", "en", "kw")
    for kind, text in zip(kinds, blocks[:9], strict=True):
        doc.item(kind, text.removeprefix("# ").replace("\n", " "))
    body = iter(blocks[9:])
    for block in body:
        if block.startswith("## "):
            doc.heading(block[3:])
        elif block.startswith("表 "):
            english, grid = next(body, ""), next(body, "")
            check(english.startswith("Table ") and grid.startswith("|"), "提案缺少英文表题或表格")
            cells = [[v.strip() for v in row.strip().strip("|").split("|")]
                     for row in grid.splitlines()]
            check(len(cells) > 2 and all(len(row) == 3 for row in cells)
                  and all("---" in v for v in cells[1]), "提案表格应有三列")
            doc.table(re.sub(r"^表 +\d+\s+", "", block),
                      re.sub(r"^Table +\d+\s+", "", english),
                      cells[0], cells[2:], [68, 264, 178], "lll")
        else:
            doc.add(block.replace("\n", " "))
    doc.save()


TITLE = "Qwen3-4B 中 FP8 键值缓存的存储开销与检索表现"
SUBTITLE = "Storage Cost and Retrieval Performance of FP8 KV Caches in Qwen3-4B"
AUTHOR = "算法分析与设计课程实验 第12小组"
MEMBERS = (
    ("（组长）冯高阳", "2601210306", "统筹分工，设计实验一至三。实验一实现 FP8 量化与反量化，支持逐张量和逐头缩放"),
    ("韩雨", "2601210644", "负责实验四的全层量化验证和实验五的混合精度选块，制作 PPT 并汇报"),
    ("刘锦涛", "2601210380", "负责实验三，在 vLLM 中比较 BF16 与 FP8 的缓存容量和推理时延"),
    ("闫墨轩", "2601210515", "完成手算与边界测试，独立复算关键指标，编写复现说明"),
    ("于瑞梓", "2601210531", "负责实验二，在本地 GPU 上测量单层误差、KV 缓存存储占用和耗时"),
    ("倪光辉", "2601210405", "分析实验数据，绘制图表并撰写实验报告"),
)
EXTRA = REPO + "/tree/" + VERSION
retrieval = rows("retrieval")
pairs = rows("block_pairs")


def manuscript():
    from paper import Paper
    doc = Paper(HOME, TITLE, AUTHOR)
    p = doc.add
    h = doc.heading
    s = doc.section
    table = doc.table
    fig = doc.figure
    note = doc.note
    doc.front(SUBTITLE, MEMBERS,
        "本文在 RTX 4090 D 上以 Qwen3-4B 为测试模型，比较两种 FP8 格式和两种缩放粒度对键值缓存容量、解码时延和检索准确率的影响。在 4 GiB 缓存预算下，FP8 将 vLLM 的缓存容量由 29,120 个 Token 提高至 58,240 个。输入长度为 4096 Token 时，服务端每个输出 Token 的时延中位数下降 3.08%。本地解码时，逐层还原 FP8 缓存增加了耗时。混合精度方案将四分之一的块保留为 BF16。与随机选块相比，按注意力选块的平均 KL 散度降低了 55.2%，两种策略在 36 道加测题中均命中 14 道。",
        "键值缓存，FP8 量化，混合精度，注意力机制，检索",
        "We evaluated two FP8 formats and two scaling granularities for the key and value caches of Qwen3-4B on an RTX 4090 D. With a 4 GiB cache budget, FP8 increased vLLM capacity from 29,120 to 58,240 tokens. For a 4096-token prompt, median time per output token after the first decreased by 3.08%. In local decoding, restoring the cache to BF16 at each layer increased latency. When one quarter of the blocks remained in BF16, attention-based selection reduced mean KL divergence from the BF16 reference by 55.2% relative to random selection. Both policies answered 14 of 36 retrieval questions correctly.",
        "KV cache, FP8 quantization, mixed precision, attention, retrieval")
    h("1　引言")
    p("自回归模型在每一步解码时都要读取前文的键和值。对于长度为 4096 Token 的序列，Qwen3-4B 的 BF16 键值缓存每层占 16 MiB，36 层共占 576 MiB。FP8 可将每个元素的存储量减半，读取时的格式转换和缩放则会引入额外开销。")
    p("本文先在单层测量量化误差与缓存还原开销，再用相同的输入测量 vLLM 服务时延。全层实验对比 8 种缓存方案在 45 道检索题上的逐位预测和整题命中情况，评估量化对检索准确率的影响。")
    p("服务时延分为两项。首个 Token 时延（TTFT）衡量从发出请求到收到首个非空数据包的时间。每个输出 Token 的时延（TPOT）衡量首个 Token 之后的平均生成间隔。两项指标分别反映初始响应速度和后续生成速度。")
    note("数据来源　单层与服务实验记录见文献 [1,4]。全层实验采用 12 月 24 日归档的 360 条记录 [2]。")
    doc.page()

    h("2　量化方法与边界检验")
    s("2.1　缩放因子的计算与作用")
    p("不同注意力头的取值范围可能相差数个数量级。例如，两个头的绝对值峰值分别为 0.0002 和 60 时，若共用由较大峰值确定的缩放因子，较小的非零值可能在舍入后变为零。逐头缩放为每个头单独计算缩放因子，可以降低这种下溢风险。")
    p("函数 quantize 和 dequantize 分别执行量化与反量化 [1]。键张量 K 和值张量 V 的形状均为 [Hkv, T, D]，两者分别计算缩放因子 s。逐张量缩放取整个张量的绝对值最大值 a。逐头缩放沿序列长度 T 和头维度 D 求绝对值最大值，得到形状为 [Hkv, 1, 1] 的峰值张量。")
    table("FP8 编码和还原规则", "Encoding and restoration rules for FP8",
          ["步骤", "计算方法"], [
          ["可表示范围", "最大有限值 M 在 E4M3FN 下为 448，在 E5M2 下为 57,344。"],
          ["计算尺度", "峰值为零时 s = 1。其余情况取 a / M 与 FP32 最小正正规数中的较大值。"],
          ["写入", "以 FP32 计算 x / s，裁剪至 [−M, M]，再舍入为 FP8。"],
          ["读取", "将码值转换为 FP32，乘以相应的 s，再转换为 BF16。"]], [83,427], "ll")
    p("设张量的元素数为 N = Hkv × T × D。计算峰值和转换码值各需遍历一次张量，量化与反量化的时间复杂度均为 O(N)，中间张量占用 O(N) 空间。两种方案均需 N 字节存储码值。对于单个张量，逐张量和逐头缩放分别需 4 B 和 4Hkv B 存储 FP32 缩放因子。")
    s("2.2　三头算例与 CPU 边界测试")
    p("算例采用形状为 [3, 2, 2] 的张量。第一个头的元素均为零，第二个头为 [0.0001, −0.0002, 0.0001, 0]，第三个头为 [30, −60, 30, 0]。在 E4M3FN 逐张量缩放下，0.0001 除以缩放因子 60 / 448 后约为 0.000747，低于最小正次正规数的一半（约 0.000977），因此舍入为零。逐头缩放以第二个头的峰值 0.0002 计算缩放因子，该元素对应的码值为 224。")
    toy = checkset["review"]["toy"]
    table("三头算例的实测结果", "Results for the three-head example",
          ["格式","粒度","第二个头相对 L2","非零变零","显式裁剪","单张量字节"], [
          [r["format"].split("_")[-1].upper(), GNAME[r["grain"]], f"{100*r['relative_l2_per_head'][1]:.3f}%",
           f"{r['underflow_nonzero']}/{r['nonzero_count']}", f"{r['explicit_clip']}/12", str(r["single_tensor_bytes"])]
          for r in toy], [86,64,116,82,78,84])
    note("非零值舍入为零的比例以 6 个非零元素为分母，裁剪比例以全部 12 个元素为分母。第一、第三个头均可精确还原。原始 BF16 张量占 24 B。")
    p("独立测试记录显示，CPU 环境下的 4 项公开测试和 18 项自选测试全部通过 [3]。程序对空维度、张量阶数错误、非有限值和非法缩放因子均报告异常，并保留非连续输入的原始内容。若将元素均为 10 的输入误裁剪至 1，相对误差将达到 90%，超过公开测试规定的 10% 上限。GPU 测量环境跳过了 pytest。")
    doc.page()

    h("3　实验设计")
    s("3.1　模型、设备与输入")
    p("单层与服务实验均使用 RTX 4090 D 和 BF16 权重的 Qwen3-4B，驱动版本为 580.105.08，Python 版本为 3.12.3。两组记录中的模型版本号均为 1cfa9a7208912126459214e8b04321603b3df60c。实验从本地目录加载模型，未单独核验权重文件的哈希值。")
    table("单层与服务实验的对照条件", "Experimental settings for local kernels and serving",
          ["项目","单层算子","HTTP 服务"],[
          ["软件","PyTorch 2.8.0+cu128，Transformers 4.57.3","vLLM 0.32.0，PyTorch 2.13.0，Triton 3.7.1"],
          ["计算路径","直接执行 SDPA 或还原后执行 SDPA","TRITON_ATTN，BF16 或 FP8 E4M3"],
          ["配对条件","同一数据文件、长度与层号","同一输入，每次生成 64 Token"],
          ["采样","每阶段预热 3 轮，再测 3 轮","每条请求预热 1 轮，再测 3 轮"],
          ["规模","每个格式 27 个条件，含 BF16","2 种配置 × 3 种长度 × 3 轮"]],[68,221,221],"lll")
    p("实验将随机种子固定为 42，从区间 [1000, 12000) 内的整数中等概率、有放回地抽样，生成 Token ID。生成各长度的序列时均重置随机种子，因此短序列是长序列的前缀。模型对合成序列执行前向计算，得到查询张量 Q、键张量 K 和值张量 V。服务实验复用相同的 Token ID。每种长度对应一条提示，三轮测量均使用该提示，用于估计同一输入下的计时波动，独立样本量仍为 1。")
    s("3.2　预实验与正式测量")
    p("预实验在第 0 层使用 64 个 Token，验证 E4M3FN 量化的正确性。逐张量缩放下，K、V 和注意力输出的相对 L2 误差依次为 2.4635%、2.6346% 和 3.3625%。逐头缩放下，三项误差依次为 2.4188%、2.6337% 和 3.3710%。两种方案均通过检查，正式统计排除了预实验的计时结果。")
    p("正式测量选取第 0、18 和 35 层，序列长度分别为 512、2048 和 4096 Token。每层保留最后 4 个查询，Q 的形状为 [32, 4, 128]，K 和 V 的形状均为 [8, T, 128]。计算参考输出时，每个 KV 头对应 4 个查询头，因果掩码依据查询的绝对位置生成。")
    s("3.3　误差阈值与计时条件")
    p("相对 L2 误差为差值的 L2 范数与参考值的 L2 范数之比，分母下限为 1e−12。E4M3FN 和 E5M2 的 K、V 误差上限分别为 10% 和 20%，注意力输出的误差上限均为 50%。36 个 FP8 条件全部通过检查。E4M3FN 的 K、V 最大误差分别为 2.715% 和 2.705%，E5M2 分别为 5.436% 和 5.377%。上述阈值用于筛查实现错误，检索准确率由全层实验评估。")
    p("误差测量对所有方案使用相同的 Q、K 和 V。性能测量时，驱动在计时前随机翻转部分 FP8 码值的符号，避免复用上一轮的还原结果。BF16 基线保留原值。因此，各方案的张量形状和 Q 一致，读取的 K、V 数值存在差异。")
    doc.page()

    h("4　单层误差与存储开销")
    s("4.1　格式和缩放粒度对误差的影响")
    p("固定序列长度、层号和缩放粒度后，两种 FP8 格式共形成 18 组配对。在每组比较中，E4M3FN 的 K、V 和注意力输出相对 L2 误差均低于 E5M2。缩放粒度的影响则因层号和序列长度而异。")
    fig("01_attention", "不同层与序列长度下的 Attention 相对 L2 误差", "Relative L2 error of attention outputs across layers and sequence lengths")
    note("每个单元格对应一次误差测量，计时实验另行重复 3 轮。原始范数记录在两份正式测量文件的 error_norms 字段中 [1]。")
    body = []
    for r in rows("by_variant"):
        def pct(k):
            return f"{100*float(r[k]):.3f}%"
        body.append([r["format"], GNAME[r["variant"]], pct("k_rel_l2_median"), pct("v_rel_l2_median"),
                     pct("attention_rel_l2_median"), pct("attention_rel_l2_min")+" ～ "+pct("attention_rel_l2_max")])
    table("每种方案在九个条件下的误差", "Errors across nine conditions per configuration",
          ["格式","粒度","K 中位数","V 中位数","Attention 中位数","Attention 范围"],
          body,[70,56,74,74,106,130])
    p("与逐张量缩放相比，E4M3FN 采用逐头缩放后，9 个条件中 K、V 和注意力输出误差下降的条件数分别为 6、4 和 5。E5M2 的对应结果为 6、5 和 3。两种格式合计有 8 组的注意力输出误差下降。以 E4M3FN 为例，2048 Token 时第 18 层的输出误差由 5.92% 降至 4.59%，4096 Token 时第 35 层的输出误差由 3.84% 升至 5.62%。")
    s("4.2　键值误差与注意力输出误差的关系")
    p("在第 18 层、2048 Token 条件下，E5M2 由逐张量改为逐头缩放后，K 的误差由 5.385% 降至 5.329%，V 的误差由 5.280% 降至 5.259%，注意力输出误差却由 7.955% 升至 9.210%。K 的误差通过与 Q 的内积影响 softmax 权重，V 的误差再按调整后的权重累加。张量整体的相对 L2 误差只反映误差大小，未保留误差的方向及其在各位置上的分布。")
    p("在峰值缩放下，E4M3FN 比 E5M2 多一个尾数位，有助于减小舍入误差。当各头的取值范围差异较大时，E5M2 较宽的指数范围有助于保留小幅值元素（表 2）。单层实验未记录各头的峰值，因此无法据此确定层间误差差异的成因。")
    doc.page()

    s("4.3　单层存储量与保留副本的代价")
    p("单层 K 和 V 共含 2 × 8 × T × 128 个元素。BF16 和 FP8 每个元素分别占 2 B 和 1 B。逐张量缩放为 K 和 V 各存储一个 FP32 缩放因子，逐头缩放共存储 16 个。两者的存储量相差 56 B。")
    data = []
    for t in LENGTHS:
        a,b = [pick(storage,format="E4M3FN",variant=g,length=t,layer=35) for g in GRAINS]
        data.append([str(t), f"{int(a['bf16_bytes']):,}", f"{int(a['stored_bytes']):,}",
                     f"{float(a['saving_pct']):.5f}%", f"{int(b['stored_bytes']):,}",
                     f"{float(b['saving_pct']):.5f}%"])
    table("单层键值缓存的常驻字节数", "Resident bytes per layer including scale factors",
          ["Token","BF16（B）","逐张量（B）","节省率","逐头（B）","节省率"], data, [59,94,94,86,91,86])
    note("节省率 = 1 − FP8 字节数 / BF16 字节数。所测 3 层的存储量相同。1 MiB = 1,048,576 B。")
    p("保留反量化后的 BF16 副本可以减少重复还原操作，同时增加常驻存储量。图 2 显示，序列长度为 4096 Token 时，逐头量化的 FP8 缓存占 8 MiB 加 64 B。额外保留一份 BF16 副本后，常驻存储量增至 24 MiB 加 64 B，超过单独存储 BF16 所需的 16 MiB。")
    fig("02_storage", "保留 BF16 副本对常驻存储量的影响", "Resident storage with and without a restored BF16 copy")
    s("4.4　缓存读取阶段的新增显存峰值")
    stats = []
    for g,field,n in [("bf16","attention","BF16 直接读取"),("head","encode","FP8 写入"),
                      ("head","decode","FP8 反量化"),("head",FULL,"FP8 完整读取"),("head",HIT,"恢复副本命中")]:
        a = pick(stages,format="E4M3FN",variant=g,length=4096,layer=35,stage=field)
        stats.append([n,field,f"{float(a['extra_bytes_median'])/2**20:.3f}",f"{float(a['cuda_ms_median']):.4f}",
                      f"{float(a['wall_ms_median']):.4f}"])
    table("第 35 层的新增显存峰值与阶段耗时", "Additional peak allocation and timing at layer 35",
          ["第 35 层","记录字段","新增峰值 MiB","CUDA ms","墙钟 ms"], stats,[102,159,92,81,76],"llrrr")
    note("4096 Token，E4M3FN 逐头缩放。每轮新增峰值为分配峰值与计时前已分配量之差，表中取 3 轮中位数。")
    p("FP8 完整读取的新增显存峰值比 BF16 直接读取高 16 MiB，差值与一对 BF16 键值张量的大小相同。驱动将 8 个 KV 头扩展至 32 个查询头，返回张量和中间结果均计入峰值。表 6 反映各阶段的新增分配量，整卡可用显存还取决于测量前的占用情况。")
    doc.page()

    h("5　单层读取与服务时延")
    s("5.1　单层反量化与注意力计算耗时")
    p("单层实验将反量化和注意力计算合并计时，作为 FP8 完整读取耗时。36 组配对结果中，FP8 完整读取的 CUDA 耗时为 BF16 直接读取的 1.39～2.27 倍，同步墙钟耗时也均高于 BF16 基线。")
    fig("03_time", "完整读取与直接读取的耗时比", "Latency of restoration plus attention relative to direct BF16 attention")
    note("每行含 9 组同层、同长度的比较，基线取自同一文件。比值按 3 轮耗时的中位数计算，横线表示比值范围。")
    data = []
    for fmt in FILES:
        for t in LENGTHS:
            def pair(g, field):
                r = pick(bylen,format=fmt,length=t,variant=g,stage=field)
                return f"{float(r['cuda_ms_median']):.3f} / {float(r['wall_ms_median']):.3f}"
            for g in GRAINS:
                data.append([fmt,str(t),GNAME[g],pair("bf16","attention"),pair(g,"encode"),
                             pair(g,"decode"),pair(g,HIT),pair(g,FULL)])
    table("三种输入长度的分阶段耗时（ms）", "Stage latency by input length in milliseconds",
          ["格式","Token","粒度","BF16 直接","FP8 写入","反量化","副本命中","完整读取"], data,
          [51,42,42,75,75,75,75,75], "lclccccc")
    note("每格依次列出 CUDA Event 耗时和同步墙钟耗时。各层先取 3 轮中位数，再对 3 层的结果取中位数。")
    p("在第 35 层、4096 Token 条件下，E4M3FN 逐头缩放的完整读取耗时为 0.6327 ms，BF16 直接读取耗时为 0.4110 ms，相差约 0.22 ms。前者需要读取码值、转换数据类型、应用缩放因子并写回 BF16 张量，再由缩放点积注意力（SDPA）算子读取。现有记录缺少各内核的独立计时，无法分解这部分耗时。")
    p("两份测量文件共包含 378 条必测记录和 108 条副本命中记录。缓存写入发生在存储阶段，副本命中时跳过反量化。完整读取耗时采用 decode_then_attention 的联合测量值，各阶段单独测得的中位数不具备可加性。")
    p("同一条件下的计时结果存在波动。在 E4M3FN 的测量记录中，512 Token、第 18 层的 BF16 基线在三轮中的 CUDA 耗时依次为 0.2255、0.3238 和 0.3450 ms。每组仅重复 3 轮，现有样本量不足以判断两种缩放粒度之间的微小耗时差异能否稳定复现。")
    doc.page()

    s("5.2　固定 4 GiB 缓存预算下的容量")
    p("两次启动 vLLM 0.32.0 时，仅将键值缓存类型分别设为 auto 和 fp8_e4m3。每块容纳 16 个 Token，最大序列长度为 4608 Token，张量并行度为 1，前缀缓存和推测解码均关闭。启动日志 [4] 显示，BF16 分配了 1,820 个块，可容纳 29,120 个 Token。FP8 分配了 3,640 个块，可容纳 58,240 个 Token。")
    p("FP8 将缓存池的总容量提高到 BF16 的两倍，单条序列的长度上限仍为 4608 Token。实验采用串行请求，尚未测量并发负载下的吞吐量变化。")
    s("5.3　首个 Token 时延与后续生成时延")
    body = []
    for t in LENGTHS:
        for label in ("bf16","fp8"):
            r = pick(services,length=t,label=label)
            def span(k):
                v = [float(r[k+"_"+a]) for a in ("median","min","max")]
                return [f"{v[0]:.4f}",f"{v[1]:.4f} ～ {v[2]:.4f}"]
            body.append([t,label.upper(),*span("ttft_ms"),*span("tpot_ms")])
    table("服务时延的中位数和范围", "Median and range of serving latency across three runs",
          ["输入","KV 类型","TTFT 中位数","TTFT 范围","TPOT 中位数","TPOT 范围"],
          body,[51,56,83,124,89,107])
    note("TTFT 为请求发出至首个非空数据包到达的时间（ms），TPOT 为后续各 Token 的平均生成间隔（ms/Token）。")
    fig("04_service", "FP8 相对 BF16 的服务时延变化", "Relative change in serving latency from BF16 to FP8")
    p("输入长度为 512 Token 时，将 BF16 替换为 FP8 后，TTFT 中位数由 50.30 ms 增至 52.62 ms，增幅为 4.61%，TPOT 中位数下降 0.64%。输入长度为 4096 Token 时，TTFT 和 TPOT 中位数分别下降 2.11% 和 3.08%。三种输入长度下，FP8 的 TPOT 中位数均低于 BF16。")
    p("18 次正式请求均按输入 ID 配对。采样温度设为 0，忽略提前结束标记，每次生成 64 个 Token，首包包含 1 个 Token。输入长度为 512、2048 和 4096 Token 时，两种缓存方案在相同位置生成相同 ID 的数量分别为 12、41 和 0。自回归生成中的早期差异会影响后续预测，因此第 6 节另用具有标准答案的检索任务评估准确率。")
    s("5.4　单层算子与服务端的计时差异")
    p("单层实验显式还原完整的 BF16 张量，vLLM 的 Triton 后端则在注意力计算中完成 FP8 转换和缩放 [5,6]。长前缀下的读取量减少可能影响时延，实验未直接测量带宽。根据配置推断，K 和 V 的缩放因子默认为 1.0，日志未逐层记录。服务实验先测 FP8，后测 BF16，HTTP 时延还包含调度、采样与传输开销，现有数据难以分离各因素的影响。")
    doc.page()

    h("6　实验四　全层 KV 量化与检索")
    s("6.1　全层前缀缓存的存储与解码开销")
    p("实验四 [2] 评估 36 层键值缓存量化对解码时延和检索准确率的影响。各方案对同一道题复用 BF16 预填充得到的前缀。每步解码时，各层将量化的前缀 K、V 还原为 BF16，与新增的 BF16 键值拼接后计算注意力。模型以提示的最后一个 Token 为起点，执行 8 步贪心解码。")
    p("实验使用 RTX 4090 D、PyTorch 2.8.0+cu128 和 Transformers 4.57.3。基础测试在每种长度的前部、中部和后部各放置一次检索目标，共 9 题。加测采用相似的项目编号，包含 18 道直接检索题和 18 道两跳检索题。两跳检索先根据别名定位项目，再查询对应的六位码。每题比较 8 种方案，含第 7 节的 3 种混合精度策略，共 360 条记录。")
    fig("05_prefix", "基础轮 4096 Token 前缀的存储与解码时间", "Prefix storage and decoding time for 4096 tokens in the basic set")
    note("每题将 8 步同步计时的总耗时除以 8，再对 3 道题取中位数。前缀存储量仅统计 K、V、缩放因子和必要索引，排除模型权重、还原临时量和新增键值。")
    p("8 种方案在基础测试中均命中全部 9 题。前缀长度为 4096 Token 时，纯 FP8 方案将 36 层的前缀存储量由 576 MiB 降至约 288 MiB，单步解码耗时由 32.60 ms/Token 增至 45.88～47.08 ms/Token。前缀每题只打包一次，解码时则逐步还原。图 5 统计本地模型的前向计算与选词耗时，第 5 节的服务 TPOT 还包含服务端调度和传输开销。")
    s("6.2　相似编号下的直接检索与两跳检索")
    def result(m):
        return pick(retrieval, dataset="dense", T="all", mode=m)
    data = []
    for m in ("bf16", "e4t", "e4h", "e5t", "e5h"):
        r = result(m)
        data.append([LABEL[m], r["direct_hits"]+"/18", r["twohop_hits"]+"/18", r["hits"]+"/36",
                     r["agree"]+"/216", f"{float(r['kl']):.6f}"])
    table("加测中的整题命中和逐位置预测", "Exact matches and token predictions on the harder set",
          ["方案","直接检索","两跳检索","整题命中","首选一致","平均 KL（nat）"], data, [107,72,72,72,81,106])
    p("评分以回答中第一个独立的六位码为准。4096 Token 条件下，编号为 2 的样本要求检索 P2392，标准答案为 175742。BF16 输出 315742，E4M3FN 逐张量方案输出 175742。两种方案仅在该题上的判分结果不同。给定正确答案前缀时，两者在 6 个位置上的首选预测均相同。表 9 中各方案的两跳检索命中数均为 0，结果可能受 8 步生成上限和评分规则影响。")
    doc.page()

    h("7　实验五　混合精度下的选块策略")
    s("7.1　固定 BF16 占比下的三种选块策略")
    p("混合精度方案在每层以 16 个 Token 为一块，K 和 V 共用选块结果。对于长度为 4096 Token 的前缀，256 个块中有 64 个保留 BF16，其余 192 个按 E4M3FN 逐头量化。三种策略分别保留最近的块、按固定随机种子抽取的块和注意力得分最高的块。")
    p("注意力选块使用前缀末尾的 16 个查询。各层先对因果注意力权重沿查询头和查询位置取平均，再对块内各位置的权重求和，按得分从高到低选块。评分过程仅使用前缀信息。计入缩放因子和恢复原顺序所需的索引后，三种方案的前缀均占 360.07 MiB，较 BF16 节省 37.49%。")
    table("混合精度的时间开销和答题表现", "Timing and retrieval results with a fixed BF16 block budget",
          ["留块策略","打包 ms","打分 ms","解码 ms/Token","首选一致","命中","平均 KL（nat）"],
          [[LABEL[m], *[f"{float(pick(retrieval, dataset='basic', T=4096, mode=m)[k+'_median']):.2f}"
                        for k in ("pack_ms","score_ms","decode_ms_token")],
            result(m)["agree"]+"/216", result(m)["hits"]+"/36", f"{float(result(m)['kl']):.6f}"]
           for m in HYBRID], [77,61,60,93,72,51,96])
    note("耗时取基础测试中 4096 Token 条件下 3 道题的中位数。每个请求只需一次打包，注意力策略另计一次打分。右侧三列统计 36 道加测题的 216 个答案位置及整题结果。")
    s("7.2　逐位置预测分布与整题命中率")
    p("逐位置评估以标准答案中已知的前序数字为条件，比较各方案与 BF16 在当前位置概率最高的 Token，并计算以 BF16 为参照的 KL 散度。对 6 个位置取平均后，KL 散度越小，预测分布越接近 BF16。整题评估采用贪心解码，模型根据已生成的数字继续预测，早期偏差可能逐位传递。")
    fig("06_blocks", "不同长度下三种选块策略的平均 KL 散度（千分之一 nat）", "Mean KL divergence by block selection policy and prefix length in units of 0.001 nat")
    p("在 36 道加测题中，按注意力选块的 KL 散度在 25 道题上低于随机选块，全部题目的均值降低 55.2%。差异主要来自 2048 Token 组，该组 12 道题中有 11 道的 KL 散度下降，均值由 0.016232 降至 0.000660 nat。合并 512 和 4096 Token 两组的 24 道题后，随机选块和按注意力选块的平均 KL 散度分别为 0.002868 和 0.004596 nat，随机选块的均值更低。")
    p("与 BF16 相比，随机选块的首选预测在 216 个位置上全部一致，按注意力选块有 215 个位置一致。三种混合精度策略与 BF16 均命中 14 道题，两跳检索均为 0/18。在 4096 Token 的基础测试中，按注意力选块还需为每个请求计算一次得分，耗时中位数为 7.31 ms。")
    doc.page()

    h("8　复核与讨论")
    s("8.1　原始记录与指标复算")
    r = pick(detail,file="01-local.json",case="4096-layer-35-head",metric="attention_rel_l2")
    p(f"在 01-local.json 的 4096-layer-35-head 记录中，注意力输出的差值范数为 {r['diff_norm']}，参考范数为 {r['reference_norm']}。两者之比为 {float(r['recomputed']):.10f}，对应的相对 L2 误差为 {100*float(r['recomputed']):.6f}%。两份正式记录中的 108 项相对误差和服务实验的 18 轮 TPOT 均与独立复核结果一致 [3]。")
    rows2 = []
    for lab in ("bf16","fp8"):
        vals = [float(pick(rounds,label=lab,length=4096,repeat=i)["tpot_ms"]) for i in range(1,4)]
        rows2.append([lab.upper(),*[f"{x:.6f}" for x in vals],
                      f"{float(pick(services,label=lab,length=4096)['tpot_ms_median']):.6f}"])
    table("4096 Token 条件下逐轮 TPOT（ms/Token）","Time per output token for the 4096-token prompt",
          ["KV 类型","第 1 轮","第 2 轮","第 3 轮","中位数"],rows2,[90,105,105,105,105])
    p("在 fp8.json 记录的 4096 Token 请求中，第 2 轮的首包和末包分别在请求发出后 317.582443 ms 和 901.303157 ms 到达。首包包含 1 个 Token，余下 63 个 Token 的生成时间为两次到达时间之差。该轮 TPOT 为 (901.303157 − 317.582443) / 63 ≈ 9.265408 ms。根据表 11 的三轮中位数，FP8 相对 BF16 的 TPOT 变化率为 (9.265408 / 9.560103 − 1) × 100% ≈ −3.08%。")
    p("两份 records.jsonl 中的记录按题集、长度、题号和方案匹配，整题得分依据预测文本复算。按 36 道加测题的未舍入均值计算，注意力选块的平均 KL 散度比随机选块低 55.15%（约 55.2%）。由于未保存完整的逐位置预测分布，KL 散度和首选一致数按归档的逐题指标汇总。")
    s("8.2　失败记录与实验局限")
    p("早期服务实验因 CUDA 编译器与头文件不兼容，在编译 FlashInfer 的 FP8 预填充内核时失败 [4]。该轮仅 BF16 完成测量，整组数据已从配对统计中排除。后续实验统一使用 Triton，并关闭 FlashInfer 采样器，获得了完整的配对结果。更早的 Ninja 路径和采样编译问题仅有组员记录。")
    p("独立复核归档中的 449 项检查均通过。报告组核对了 5 份数据文件和 3 份测量源码的哈希值，并依据已有记录复算指标，未重新执行 GPU 实验。全层实验未单独保存驱动与权重版本，三类方案按 BF16、纯 FP8、混合精度的顺序测量，后两类各自内部的顺序随机。前缀存储量未计入共享参考前缀，实际进程的显存峰值还包括其他分配。")
    h("9　结论")
    p("在 4 GiB 预算下，FP8 使 vLLM 的缓存容量翻倍。4096 Token 条件下，服务 TPOT 中位数下降 3.08%，本地逐层还原缓存的解码耗时则增加。E4M3FN 采用逐头缩放后，9 个条件中的最大注意力输出误差由 6.76% 降至 6.26%，部分条件下逐张量缩放的误差更低。按注意力选块降低了总体平均 KL 散度，整题命中数与随机选块相同。后续可增加解码步数、扩充提示样本并交替安排测试顺序，分别评估两跳检索和时延差异的稳定性。")
    doc.references([
        ("项目组. 单层量化与 GPU 测量记录. 2026. 快照 edd592a.", REF+"/results/member2_1215"),
        ("项目组. 全层 KV 量化与混合精度选块. 2026. 快照 9abe974.", EXTRA+"/experiments6"),
        ("项目组. 三头算例、边界检查与独立复算. 2026.", REF+"/review4"),
        ("项目组. vLLM 配置、失败日志及配对测量. 2026.", REF+"/results"),
        ("vLLM. Quantized KV Cache. Documentation, v0.32.0.", VLLM),
        ("vLLM. Triton unified attention implementation, v0.32.0, lines 1118 to 1123.", CODE)])
    doc.save()



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true", help="仅生成实验报告的 PDF、Word 和 Markdown")
    mode.add_argument("--proposal-only", action="store_true", help="仅从 Proposal.md 生成提案 PDF 和 Word")
    args = parser.parse_args()
    if args.proposal_only:
        proposal()
        raise SystemExit(0)
    check(checkset["service"]["capacity_tokens"] == {"bf16":29120, "fp8":58240}
          and checkset["service"]["first_to_last"] == ["fp8","bf16"]
          and checkset["rows"]["local_rounds"] == 486
          and checkset["rows"]["service_rounds"] == 18, "固定版报告的数据版本")
    check(len(retrieval) == 64 and len(pairs) == 12 and
          all(int(r["hits"]) == 9 for r in retrieval if r["dataset"] == "basic" and r["T"] == "all")
          and [int(pick(retrieval, dataset="dense", T="all", mode=m)["hits"]) for m in LABEL]
          == [14,15,14,14,14,14,14,14] and
          round(float(pick(pairs,T="all",comparator="random")["reduction_pct"]),1) == 55.2,
          "全层实验数据版本")
    install_fonts()
    if not args.report_only:
        proposal()
    manuscript()
