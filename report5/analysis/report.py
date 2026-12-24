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
AUTHOR = "算法分析与设计课程实验 01 项目组"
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
    doc.front(SUBTITLE,
        "生成一个新词，模型还得回头读前文留下的键和值。把这部分缓存压到原来的一半，每一步也会更快吗？我们在 RTX 4090 D 上用 Qwen3-4B 比较了两种 FP8 格式和两种缩放粒度，并分别在 vLLM 服务和 36 层解码中测了时延。固定 4 GiB 后，服务可缓存的 Token 从 29,120 增至 58,240。输入长 4096 Token 时，后续每个 Token 的延迟下降 3.08%。本地逐层还原缓存却更慢。保留四分之一的块为 BF16 时，按注意力选块比随机选块的平均 KL 散度低 55.2%，两者在 36 道加测题上都答对 14 道。压缩带来的空间收益很稳定，速度和答题表现则取决于读法和任务。",
        "键值缓存，FP8 量化，混合精度，注意力机制，检索",
        "We measured how FP8 key and value caches affect memory use, latency and retrieval in Qwen3-4B on an RTX 4090 D. We compared two FP8 formats at two scaling granularities and evaluated both a vLLM service and an explicit restoration path across all 36 layers. A fixed 4 GiB pool held twice as many tokens with FP8. For a 4096-token prompt, median time per output token after the first fell by 3.08% in vLLM. Restoring each layer to BF16 during local decoding took longer than reading BF16 directly. With one quarter of the blocks kept in BF16, attention-based selection reduced mean KL divergence by 55.2% relative to random selection. Both policies answered 14 of the 36 harder queries correctly. A closer match to the reference distribution did not translate into more correct answers on this set.",
        "KV cache, FP8 quantization, mixed precision, attention, retrieval")
    h("1　引言")
    p("同一段 4096 Token 的前文，在 Qwen3-4B 的一层里只占 16 MiB。模型有 36 层，合起来就是 576 MiB。生成的答案哪怕只有六位数字，这段前文也要在每一步参与计算。把它存得更紧凑，省下来的显存很好算。至于读一次要花多久，得看代码究竟怎么读。")
    p("我们从单层入手，量出舍入误差和还原开销，再用相同的输入跑服务。注意力输出偏了一点，模型会把本来能查对的编号写错吗？为此，我们让八种缓存方案各做了 45 道题，逐题对照它们给出的答案。")
    p("有两种时间很容易混在一起。一次请求发出去，等多久才看见开头，是首个 Token 时延（TTFT）。答案已经开始往外出，接下来平均隔多久出一个 Token，才是每个输出 Token 的时延（TPOT）。这次实验里，同一条短请求的两个指标甚至朝着相反的方向变化。")
    note("数据版本　单层与服务记录见文献 [1,4]，全层实验采用 12 月 24 日归档的 360 条记录 [2]。")
    doc.page()

    h("2　量化方法与边界检验")
    s("2.1　缩放因子怎么选")
    p("先看一个容易出错的情形。一个头里最大的数只有 0.0002，另一个头的绝对值却能到 60。如果它们共用一把刻度尺，小数往往挤在零附近。把刻度分开，小数就有机会保留下来。")
    p("本组的 quantize 和 dequantize 分别负责写入与还原 [1]。键 K 和值 V 的形状都是 [Hkv, T, D]，各自计算缩放因子 s。逐张量方案在整个张量上取绝对值的最大值 a。逐头方案只沿序列长度 T 和头维度 D 求最大值，得到形状为 [Hkv, 1, 1] 的一组峰值。")
    table("FP8 编码和还原规则", "Encoding and restoration rules for FP8",
          ["步骤", "计算方法"], [
          ["可表示范围", "最大有限值 M 在 E4M3FN 下为 448，在 E5M2 下为 57,344。"],
          ["计算尺度", "全零时 s = 1。其余情况取 a / M 与 FP32 最小正正规数中的较大值。"],
          ["写入", "以 FP32 计算 x / s，裁到 [−M, M] 内，再转成 FP8 并舍入。"],
          ["读取", "把码值转回 FP32，乘以对应的 s，再转为 BF16。"]], [83,427], "ll")
    p("设 N = Hkv × T × D。找峰值要扫一遍张量，转换码值还要扫一遍。编码和解码的时间复杂度都是 O(N)，中间张量也占用 O(N) 空间。两种粒度都存 N 字节的码值，另存 FP32 尺度，逐张量要 4 B，逐头要 4Hkv B。")
    s("2.2　三头手算与 CPU 测试")
    p("取一个形状为 [3, 2, 2] 的小张量。第一个头全为零，第二个头为 [0.0001, −0.0002, 0.0001, 0]，第三个头为 [30, −60, 30, 0]。用 E4M3FN 逐张量缩放，0.0001 除以 60 / 448 只剩约 0.000747，低于最小正次正规数的一半 0.000977，结果就成了零。改用第二个头自己的峰值 0.0002，同一个数恰好能写成码值 224。")
    toy = checkset["review"]["toy"]
    table("三头算例的实测结果", "Results for the three-head example",
          ["格式","粒度","第二个头相对 L2","非零变零","显式裁剪","单张量字节"], [
          [r["format"].split("_")[-1].upper(), GNAME[r["grain"]], f"{100*r['relative_l2_per_head'][1]:.3f}%",
           f"{r['underflow_nonzero']}/{r['nonzero_count']}", f"{r['explicit_clip']}/12", str(r["single_tensor_bytes"])]
          for r in toy], [86,64,116,82,78,84])
    note("统计变零时只看原来的 6 个非零值。裁剪看全部 12 个元素。其余两个头都能精确还原，原 BF16 张量占 24 B。")
    p("4 号在 CPU 上跑过 4 项公开测试和 18 项自选测试，全部通过。空维度、秩错误、非有限值和非法尺度都会报错，非连续输入也没有被改写。比如把全 10 输入误裁到 1，误差会达到 90%，远超公开测试的 10% 上限。2 号的 GPU 环境跳过了 pytest，这里的结论来自独立测试日志 [3]。")
    doc.page()

    h("3　实验设计")
    s("3.1　模型、设备与输入")
    p("单层和服务实验都在 RTX 4090 D 上运行，模型为 Qwen3-4B，权重用 BF16。两组记录的驱动版本是 580.105.08，Python 版本是 3.12.3。模型记录的版本号为 1cfa9a7208912126459214e8b04321603b3df60c。实际加载的是本地目录，权重文件没有另做哈希核验。")
    table("单层与服务实验的对照条件", "Experimental settings for local kernels and serving",
          ["项目","单层算子","HTTP 服务"],[
          ["软件","PyTorch 2.8.0+cu128，Transformers 4.57.3","vLLM 0.32.0，PyTorch 2.13.0，Triton 3.7.1"],
          ["计算路径","直接做 SDPA 或先恢复再做 SDPA","TRITON_ATTN，BF16 或 FP8 E4M3"],
          ["配对条件","同一数据文件、长度与层号","同一输入，每次生成 64 Token"],
          ["采样","每阶段预热 3 轮，再测 3 轮","每条请求预热 1 轮，再测 3 轮"],
          ["规模","每个格式 27 个条件，含 BF16","2 种配置 × 3 种长度 × 3 轮"]],[68,221,221],"lll")
    p("输入从哪里来？我们把随机种子设成 42，在 [1000, 12000) 里抽取整数作为 Token ID。每种长度都从同一个种子开始，短序列刚好是长序列的前缀。输入是合成的，Q、K、V 则来自模型真实的前向计算。服务直接复用这批 ID。每种长度只有一条提示，重复三遍能观察计时波动，不能当成三个独立样本。")
    s("3.2　从试跑到正式测量")
    p("试跑只喂 64 个 Token，取第 0 层。E4M3FN 逐张量时，K、V 和 Attention 的相对 L2 误差依次为 2.4635%、2.6346%、3.3625%。逐头时分别为 2.4188%、2.6337%、3.3710%。两条路径都过了检查，这一轮的时间便不再放进正式统计。")
    p("正式测量选第 0、18 和 35 层，序列长取 512、2048 和 4096。每层保留末尾 4 个查询，Q 的形状为 [32, 4, 128]，K 和 V 各为 [8, T, 128]。计算参考结果时，每个 KV 头对应 4 个查询头，因果掩码按查询的绝对位置生成。")
    s("3.3　误差筛查和计时的区别")
    p("相对 L2 误差等于差值的 L2 范数除以参考范数，分母最低取 1e−12。K 和 V 的上限随格式而变，E4M3FN 为 10%，E5M2 为 20%。Attention 均按 50% 筛查。36 个 FP8 条件全部通过。E4M3FN 的 K、V 最大误差分别为 2.715% 和 2.705%。换成 E5M2，则是 5.436% 和 5.377%。这些门槛用来排查实现错误，答题质量得另测。")
    p("算误差时，所有方案拿到完全相同的 Q、K、V。计时前，驱动会在计时区间外随机翻转部分 FP8 码值的符号，以免上轮还原出来的值被直接复用。BF16 仍读原值。这里能对齐的是形状和 Q，读取的 K、V 数值会有差别。")
    doc.page()

    h("4　单层误差与存储开销")
    s("4.1　格式和缩放粒度对误差的影响")
    p("把长度、层号和缩放方式固定下来，换一次格式，就得到一对可比的结果。在全部 18 对中，E4M3FN 的 K、V 和 Attention 误差都更小。换成逐头缩放，结果却没这么整齐。")
    fig("01_attention", "不同层与序列长度下的 Attention 相对 L2 误差", "Relative L2 error of attention outputs across layers and sequence lengths")
    note("图中每格只算一次误差。重复三轮的是计时。原始范数见两份正式 JSON 的 error_norms 字段 [1]。")
    body = []
    for r in rows("by_variant"):
        def pct(k):
            return f"{100*float(r[k]):.3f}%"
        body.append([r["format"], GNAME[r["variant"]], pct("k_rel_l2_median"), pct("v_rel_l2_median"),
                     pct("attention_rel_l2_median"), pct("attention_rel_l2_min")+" ～ "+pct("attention_rel_l2_max")])
    table("每种方案在九个条件下的误差", "Errors across nine conditions per configuration",
          ["格式","粒度","K 中位数","V 中位数","Attention 中位数","Attention 范围"],
          body,[70,56,74,74,106,130])
    p("逐头缩放在 E4M3FN 的 9 个条件里让 K 误差降了 6 次，V 降了 4 次，Attention 降了 5 次。换成 E5M2，这三个数是 6、5、3。合起来看，逐头只在 8 对里改善了 Attention。举个例子，E4M3FN 在 2048 Token 的第 18 层从 5.92% 降到 4.59%，到 4096 Token 的第 35 层却从 3.84% 升到 5.62%。")
    s("4.2　K 和 V 都更准，输出怎么还会变差")
    p("第 18 层有个更直接的例子。2048 Token 下，E5M2 改成逐头后，K 的误差从 5.385% 降到 5.329%，V 从 5.280% 降到 5.259%，Attention 反倒从 7.955% 升到 9.210%。K 的误差沿 Q 投影，改变了 softmax 给各个位置的权重。V 的误差又按这套新权重累加。只看张量整体的范数，看不出偏差落在哪个位置，也看不出它的方向。")
    p("按峰值缩放后，E4M3FN 多出的一个尾数位有助于减轻舍入误差。不过，碰到表 2 那样幅度差得很远的头，E5M2 更宽的指数范围也派得上用场。真实层没有记录逐头峰值，还无法据此解释各层差异。")
    doc.page()

    s("4.3　单层存储量与保留副本的代价")
    p("单层 K、V 共含 2 × 8 × T × 128 个元素。BF16 每个元素占 2 B，换成任一 FP8 格式就只占 1 B。逐张量要给 K、V 各存一个 FP32 尺度，逐头则要存 16 个。两者只差 56 B。")
    data = []
    for t in LENGTHS:
        a,b = [pick(storage,format="E4M3FN",variant=g,length=t,layer=35) for g in GRAINS]
        data.append([str(t), f"{int(a['bf16_bytes']):,}", f"{int(a['stored_bytes']):,}",
                     f"{float(a['saving_pct']):.5f}%", f"{int(b['stored_bytes']):,}",
                     f"{float(b['saving_pct']):.5f}%"])
    table("单层键值缓存的常驻字节数", "Resident bytes per layer including scale factors",
          ["Token","BF16（B）","逐张量（B）","节省率","逐头（B）","节省率"], data, [59,94,94,86,91,86])
    note("节省率按 1 − FP8 字节数 / BF16 字节数计算。3 层的存储量相同。1 MiB = 1,048,576 B。")
    p("如果每一步都得还原，干脆把还原好的那份留下来呢？图 2 算了一笔账。4096 Token 时，只留 FP8 逐头缓存要 8 MiB 加 64 B。再留一份 BF16，常驻量就到了 24 MiB 加 64 B，比一开始直接存 BF16 还多。")
    fig("02_storage", "保留 BF16 副本对常驻存储量的影响", "Resident storage with and without a restored BF16 copy")
    s("4.4　读缓存时还需要多少显存")
    stats = []
    for g,field,n in [("bf16","attention","BF16 直接读取"),("head","encode","FP8 写入"),
                      ("head","decode","FP8 反量化"),("head",FULL,"FP8 完整读取"),("head",HIT,"恢复副本命中")]:
        a = pick(stages,format="E4M3FN",variant=g,length=4096,layer=35,stage=field)
        stats.append([n,field,f"{float(a['extra_bytes_median'])/2**20:.3f}",f"{float(a['cuda_ms_median']):.4f}",
                      f"{float(a['wall_ms_median']):.4f}"])
    table("第 35 层的新增显存峰值与阶段耗时", "Additional peak allocation and timing at layer 35",
          ["第 35 层","记录字段","新增峰值 MiB","CUDA ms","墙钟 ms"], stats,[102,159,92,81,76],"llrrr")
    note("4096 Token，E4M3FN 逐头。每轮用分配峰值减去开始前的已分配量，再取 3 轮中位数。")
    p("完整读取比直接读取多分配了 16 MiB，正好是一对 BF16 张量的大小。驱动还会把 8 个 KV 头扩展到 32 个查询头。返回张量和中间结果都算进峰值，所以表 6 不能拿来估算整张卡还剩多少显存。")
    doc.page()

    h("5　单层读取与服务时延")
    s("5.1　还原缓存要花多久")
    p("在单层实验里，我们把反量化和注意力计算放在一起计时。36 组比较中，FP8 完整读取的 CUDA 时间都是 BF16 的 1.39～2.27 倍，同步墙钟计时也全部更长。")
    fig("03_time", "完整读取与直接读取的耗时比", "Latency of restoration plus attention relative to direct BF16 attention")
    note("每行有 9 个同层、同长度的比值。基线取自同一份文件。两条路径各取 3 轮中位数后相除，横线表示最小值至最大值。")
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
    note("每格左侧是 CUDA Event 时间，右侧是同步墙钟时间。先取每层 3 轮的中位数，再取 3 层的中位数。")
    p("以 4096 Token 的第 35 层为例。E4M3FN 逐头需要 0.6327 ms，直接读 BF16 只需 0.4110 ms。两条路径相差约 0.22 ms。前者读出码值，做完转换和缩放后还得写回 BF16，供 SDPA 再读一遍。没有单独的内核计时，我们无法把这段差值逐项分开。")
    p("两份文件合计 378 条必测记录，另有 108 条副本命中记录。写入只在存缓存时发生，命中副本又跳过了还原。完整读取直接取自 decode_then_attention，单独测得的阶段中位数不能拼成一次实测时间。")
    p("表里的小数位有时会让人高估计时精度。比如 E4M3FN 文件中，512 Token、第 18 层的 BF16 三轮分别用了 0.2255、0.3238 和 0.3450 ms。只有三轮，很难判断两种粒度间细微的快慢差别能否重现。")
    doc.page()

    s("5.2　固定 4 GiB 后能放多少 Token")
    p("我们把 vLLM 0.32.0 启动了两次，只改 KV 类型，分别取 auto 和 fp8_e4m3。每块放 16 个 Token，最大序列长 4608，张量并行度为 1，关闭前缀缓存和推测解码。启动日志 [4] 显示，BF16 能分到 1,820 个块，FP8 能分到 3,640 个。换算一下，容量就从 29,120 个 Token 增至 58,240 个。")
    p("多出来的块可以放更长的上下文，也可以留给别的请求。这次只串行发请求，并没有同时接入更多用户，因此还不知道实际吞吐能增加多少。")
    s("5.3　首个 Token 和后续 Token 的等待时间")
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
    note("TTFT 以 ms 计，指请求发出到首个非空包的时间。TPOT 以 ms/Token 计，统计后续每个 Token 的平均等待时间。")
    fig("04_service", "FP8 相对 BF16 的服务时延变化", "Relative change in serving latency from BF16 to FP8")
    p("前文短的时候，用户可能反而要多等一会儿才看到第一个字。512 Token 下，TTFT 从 50.30 ms 增加到 52.62 ms，上升 4.61%。到了 4096 Token，TTFT 和 TPOT 分别降低 2.11% 和 3.08%。三种长度里，只有 TPOT 每次比较都下降。")
    p("18 次正式请求的输入 ID 全部对齐。温度为 0，忽略提前结束标记，每次生成 64 个 Token，首包只含 1 个。两种缓存下，同位置 ID 一致的数量依次为 12、41 和 0。生成开头差一个词，后文就可能整个变掉。要看它有没有答对，还得出一道有标准答案的题。")
    s("5.4　为什么和单层结果不同")
    p("vLLM 的 Triton 后端在注意力计算里处理 FP8 转换和缩放 [5,6]。长前缀下少读一些字节可能有帮助，但这里没有测带宽。按配置推断 K、V 的尺度默认为 1.0，日志没有逐层打印。归档中先跑 FP8 再跑 BF16，HTTP 时间还含调度、采样和传输，不能把这点变化都归给量化。")
    doc.page()

    h("6　实验四　全层 KV 量化与检索")
    s("6.1　让 36 层都读压缩前缀")
    p("只测一层，很难看出误差传过 36 层后会不会改掉答案。实验四 [2] 用 BF16 做完预填充，给同一道题的各方案一份相同的前缀。每层每步都把对应的 K、V 还原到 BF16，拼上新增的 BF16 短尾，再做注意力计算。模型读入提示末尾的一个 Token 后，连续做 8 步贪心解码。")
    p("6 号用 RTX 4090 D、PyTorch 2.8.0+cu128 和 Transformers 4.57.3 跑了两轮。每种长度的基础题把目标放在前、中、后三处，共 9 题。加测把项目编号换成相似字符串，18 题直接查码，另 18 题得先用别名查项目，再查六位码。每题都跑 8 种方案，包含下一节的 3 种混合策略，共 360 条记录。")
    fig("05_prefix", "基础轮 4096 Token 前缀的存储与解码时间", "Prefix storage and decoding time for 4096 tokens in the basic set")
    note("每次同步计时 8 步，除以 8 后取 3 道题的中位数。前缀只计 K、V、尺度及必要的索引，不含权重、还原临时量或新生成部分。")
    p("基础题 8 种方案都答对了 9 道。换用纯 FP8 后，36 层前缀从 576 MiB 缩到约 288 MiB，解码却从 32.60 ms/Token 增到 45.88～47.08 ms/Token。每一步都要还原前缀，打包则每题仅做一次。这里计的是本地模型前向和选词，不能直接拿图 5 的毫秒数与上一节的服务 TPOT 比。")
    s("6.2　换成相似编号后，错在哪儿")
    def result(m):
        return pick(retrieval, dataset="dense", T="all", mode=m)
    data = []
    for m in ("bf16", "e4t", "e4h", "e5t", "e5h"):
        r = result(m)
        data.append([LABEL[m], r["direct_hits"]+"/18", r["twohop_hits"]+"/18", r["hits"]+"/36",
                     r["agree"]+"/216", f"{float(r['kl']):.6f}"])
    table("加测中的整题命中和逐位置预测", "Exact matches and token predictions on the harder set",
          ["方案","直接检索","两跳检索","整题命中","首选一致","平均 KL（nat）"], data, [107,72,72,72,81,106])
    p("判分只取回答中第一个独立的六位码。4096 Token 的第 2 号样本要查 P2392，正确码是 175742。BF16 写成了 315742，E4M3FN 逐张量答对了。两者总分就差这一题。有意思的是，给定正确上文再逐位预测，两者的首选在这六个位置上完全相同。两跳题连 BF16 也一道没答对，固定 8 步的生成预算和判分规则都可能有影响。")
    doc.page()

    h("7　实验五　混合精度下如何选块")
    s("7.1　固定四分之一的 BF16 预算")
    p("既然每个块都还原有代价，能不能让一部分块直接保留 BF16？每层按 16 个 Token 切块，K 和 V 共用选块结果。以前缀长 4096 为例，256 块里可以留下 64 块，其余 192 块按 E4M3FN 逐头压缩。可选的做法有三种，留最近的块，按固定种子随机抽，或留注意力得分最高的块。")
    p("打分只用前缀末尾 16 个查询。每层把因果注意力权重按查询头和查询位置取平均，再把同一块内的权重加起来，按分数排序。这个过程不看标准答案。算上尺度和恢复顺序用的索引，三种方案都占 360.07 MiB，比 BF16 节省 37.49%。")
    table("混合精度的时间开销和答题表现", "Timing and retrieval results with a fixed BF16 block budget",
          ["留块策略","打包 ms","打分 ms","解码 ms/Token","首选一致","命中","平均 KL（nat）"],
          [[LABEL[m], *[f"{float(pick(retrieval, dataset='basic', T=4096, mode=m)[k+'_median']):.2f}"
                        for k in ("pack_ms","score_ms","decode_ms_token")],
            result(m)["agree"]+"/216", result(m)["hits"]+"/36", f"{float(result(m)['kl']):.6f}"]
           for m in HYBRID], [77,61,60,93,72,51,96])
    note("耗时取基础轮 4096 Token 的 3 题中位数。打包和打分每请求只做一次。右侧三列来自加测 36 题，含 216 个答案位置。")
    s("7.2　分布更接近，为什么没有多答对")
    p("预测第几个数字，就把前面正确的数字喂给模型。我们逐位比较各方案与 BF16 的首选，再以 BF16 为参照，计算六个位置的平均 KL 散度。值越小，两个预测分布越接近。模型自己答题时，只能接着刚写出的数字往下猜，开头写错就可能一路错下去。")
    fig("06_blocks", "不同长度下三种选块策略的平均 KL 散度（千分之一 nat）", "Mean KL divergence by block selection policy and prefix length in units of 0.001 nat")
    p("36 道题里，按注意力选块有 25 道的 KL 比随机选块低，平均值低了 55.2%。差距主要出在 2048 Token 这一组。12 道题里有 11 道更低，均值从 0.016232 降到 0.000660 nat。只看另外两组的 24 道题，顺序就倒过来了。随机选块的平均 KL 为 0.002868 nat，按注意力选块为 0.004596 nat。")
    p("随机选块的首选在 216 个位置上全和 BF16 一致。按注意力选块少了一个位置，还多花了约 7.31 ms 打分。三种策略都答对 14 道，和 BF16 一样，两跳题仍是 0/18。若目标是多查对几个码，这批题还看不出打分的收益。")
    doc.page()

    h("8　复核与讨论")
    s("8.1　从原始记录复算")
    r = pick(detail,file="01-local.json",case="4096-layer-35-head",metric="attention_rel_l2")
    p(f"在 01-local.json 中找到 4096-layer-35-head。取 Attention 的差值范数 {r['diff_norm']}，除以参考范数 {r['reference_norm']}，得到 {float(r['recomputed']):.10f}，也就是 {100*float(r['recomputed']):.6f}%。两份正式记录中共 108 项相对误差和服务的 18 轮 TPOT 都与 4 号的独立复算一致 [3]。")
    rows2 = []
    for lab in ("bf16","fp8"):
        vals = [float(pick(rounds,label=lab,length=4096,repeat=i)["tpot_ms"]) for i in range(1,4)]
        rows2.append([lab.upper(),*[f"{x:.6f}" for x in vals],
                      f"{float(pick(services,label=lab,length=4096)['tpot_ms_median']):.6f}"])
    table("4096 Token 条件下逐轮 TPOT（ms/Token）","Time per output token for the 4096-token prompt",
          ["KV 类型","第 1 轮","第 2 轮","第 3 轮","中位数"],rows2,[90,105,105,105,105])
    p("再看 fp8.json 的第 2 轮。首包在 317.582443 ms 到达，末包在 901.303157 ms 到达。首包已经给了一个 Token，余下 63 个平均各用 (901.303157 − 317.582443) / 63 ≈ 9.265408 ms。用两组中位数相除再减 1，得到 −3.08%。")
    p("对新增的两份 records.jsonl，我们用题集、长度、题号和方案定位记录，逐题从预测文本重新判分。把 36 题的 KL 分别取平均，1 − 0.003284 / 0.007322 ≈ 55.2%。原始记录没有保存完整 logits，因此 KL 和首选一致数只能由逐题字段汇总，不能倒推出每个位置的预测分布。")
    s("8.2　失败记录与局限")
    p("早期服务测量在编译 FlashInfer 的 FP8 预填充时失败，CUDA 编译器和头文件不兼容 [4]。那一轮只有 BF16 跑完，我们把整组排除。两边改用 Triton 并关闭 FlashInfer 采样器后才得到配对结果。更早的 Ninja 路径和采样编译问题只有组员记录。")
    p("4 号归档的 449 项核对全部通过，报告组还核对了 5 份数据和 3 份测量源码的哈希。全层实验没有单独保存驱动和权重版本，测试顺序固定为 BF16、纯 FP8、混合精度。缓存字节数也不含共享参考前缀，不能等同于进程显存峰值。报告组只复算已有记录，没有重跑 GPU。")
    h("9　结论")
    p("在这些实验中，FP8 对存储的改善最稳定。要压低单层误差，可以从 E4M3FN 试起。逐头把九个条件下的最大 Attention 误差从 6.76% 降到了 6.26%，但个别层用逐张量更准。选块时也得看目标。平均 KL 最小的策略没能多答对题。下次可以把解码预算放宽，换几批提示并交替运行各方案，看看两跳检索和时延差异是否还会重现。")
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
    parser.add_argument("--proposal-only", action="store_true", help="仅从 Proposal.md 生成提案 PDF 和 Word")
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
    proposal()
    manuscript()
