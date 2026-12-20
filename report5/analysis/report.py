"""本次提交的排版源码。固定文字结论只适用于 README 指定的证据版本。"""
import json
import re
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from analyze import HOME, FILES, GRAINS, LENGTHS, COMMIT, FULL, HIT, check
from figures import (Drawing, WIDTH, FIGURES, GNAME, INK, TEXT, SEA, BLUE, ORANGE, WHITE,
                     MINT, LIGHT, GRAY, PALE, install_fonts, rows, pick, size)

REPO="https://github.com/Highsun/KV-Cache-Quantization"
REF=REPO+"/tree/"+COMMIT
VLLM="https://docs.vllm.ai/en/v0.32.0/features/quantization/quantized_kvcache/"
CODE="https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/attention/ops/triton_unified_attention.py#L1118-L1123"
W,H=A4
X=(W-WIDTH)/2
B="BoldCN"
F="SansCN"
checkset=json.loads((HOME/"tables/checks.json").read_text(encoding="utf8"))
storage=rows("storage")
bylen=rows("stages_by_length")
stages=rows("stages")
services=rows("service_summary")
detail=rows("error_norms")
rounds=rows("service_rounds")


def split(s,width,pt,font=F):
    words=re.findall(r'[A-Za-z0-9][-A-Za-z0-9_.:/%+×,]*|.',s)
    lines=[]
    line=""
    for word in words:
        if line and size(line+word,pt,font)>width and word not in "，。？！；、）】》”":
            if line[-1] in "（【《“[(":
                lines.append(line[:-1].rstrip())
                line=line[-1]+word
            else:
                lines.append(line.rstrip())
                line=word.lstrip()
        else:
            line+=word
    if line:
        lines.append(line.rstrip())
    return lines


class Page:
    def __init__(self,document,number,group,source):
        self.doc=document
        self.num=number
        self.group=group
        self.source=source
        self.blocks=[]
        self.md=[]

    def add(self,height,fn,margin=8,weight=1):
        self.blocks.append((height,fn,margin if self.blocks else 0,weight if self.blocks else 0))

    def title(self,t,lead=None,pt=22):
        self.md.append("# "+t)
        self.add(pt+7,lambda d: d.text(0,pt,t,pt,INK,B,limit=WIDTH))
        if lead:
            self.p(lead,pt=11.3,col=SEA,margin=6,weight=.1,leading=18.2,font=B)

    def h(self,t):
        self.md.append("## "+t)
        def draw(d):
            d.rect(0,2,3,13,SEA)
            d.text(10,14,t,13.1,INK,B,limit=499)
        self.add(18,draw,12,1.65)

    def p(self,t,pt=10.35,col=TEXT,margin=6,weight=1,leading=None,font=F):
        self.md.append(t)
        lineheight=leading or pt*1.62
        lines=split(t,WIDTH-5,pt,font)
        def draw(d):
            for i,line in enumerate(lines):
                d.text(0,pt+i*lineheight,line,pt,col,font,limit=WIDTH+6)
        self.add((len(lines)-1)*lineheight+pt+3,draw,margin,weight)

    def note(self,t):
        self.p(t,8.55,GRAY,4,.25,13.1)

    def call(self,t,body,tint=MINT,color=SEA):
        self.md.append("> **"+t+"**  \n> "+body)
        lines=split(body,WIDTH-31,10)
        height=30+len(lines)*15.8+7
        def draw(d):
            d.rect(0,0,WIDTH,height,tint)
            d.rect(0,0,3,height,color)
            d.text(13,18,t,11.1,color,B,limit=WIDTH-22)
            for j,line in enumerate(lines):
                d.text(13,35+15.8*j,line,10,TEXT,limit=WIDTH-19)
        self.add(height,draw,10,1.45)

    def table(self,head,body,widths,align="",pt=9.5,rh=22,focus=(),margin=7,headpt=None,bands=1):
        assert sum(widths)==WIDTH,(head,sum(widths))
        align=align or "l"+"r"*(len(head)-1)
        assert len(align)==len(widths)==len(head)
        def mdrow(r):
            return "| "+" | ".join(str(v) for v in r)+" |"
        self.md.append("\n".join([mdrow(head),mdrow([":---" if a=="l" else "---:" if a=="r"
                               else ":---:" for a in align]),*[mdrow(r) for r in body]]))
        def draw(d):
            for i,r in enumerate([head]+body):
                y=i*rh
                if i==0:
                    d.rect(0,y,WIDTH,rh,INK)
                elif ((i-1)//bands)%2==1:
                    d.rect(0,y,WIDTH,rh,PALE)
                x=0
                for j,(value,w,a) in enumerate(zip(r,widths,align,strict=True)):
                    col=WHITE if i==0 else SEA if j in focus else TEXT
                    font=B if i==0 or j in focus else F
                    fs=(headpt or pt-.25) if i==0 else pt
                    at={"r":w-6,"l":6,"c":w/2}[a]
                    d.text(x+at,y+rh*.5+fs*.36,value,fs,col,font,
                           {"r":"right","l":"left","c":"center"}[a],limit=w-9)
                    x+=w
                if i>0 and i%bands==0:
                    d.line(0,y+rh,WIDTH,y+rh,LIGHT,.45)
        self.add((len(body)+1)*rh,draw,margin,.45)

    def fig(self,key,title,src):
        fn,high,_,_=FIGURES[key]
        self.md.append("**"+title+"**\n\n!["+title+"](figures/"+key+".png)")
        def draw(d):
            d.text(0,11,title,10.5,INK,B,limit=510)
            fn(Drawing(d.c,d.x,d.y-19))
        self.add(high+20,draw,9,1.2)
        self.note(src)

    def links(self,items):
        self.md.append("  ·  ".join(f"[{txt}]({url})" for txt,url in items))
        def draw(d):
            x=0
            for txt,url in items:
                w=size(txt,9.2,B)
                d.text(x,10,txt,9.2,BLUE,B)
                d.line(x,13,x+w,13,BLUE,.45)
                d.c.linkURL(url,(d.x+x,d.y-15,d.x+x+w,d.y+1),relative=0,thickness=0)
                x+=w+19
            assert x<=WIDTH+19
        self.add(16,draw,7,1)

    def render(self):
        c=self.doc.c
        top=54
        end=773
        used=sum(h+m for h,_,m,_ in self.blocks)
        slack=end-top-used
        scale=sum(m for _,_,m,_ in self.blocks)
        print(f"{self.doc.file}, page {self.num}: flexible space {slack:.1f} pt")
        if slack<-scale*.5:
            raise ValueError(f"第 {self.num} 页排版超出页高")
        scale=1+min(0,slack)/scale
        wsum=sum(w for *_,w in self.blocks)
        unit=max(0,slack)/wsum
        d=Drawing(c,X,H)
        c.bookmarkPage("s"+str(self.num))
        c.addOutlineEntry(self.group,"s"+str(self.num))
        d.rect(0,26,11,11,SEA)
        d.rect(4,29,3,5,WHITE)
        d.text(18,35.2,"算法分析与设计    /    实验 01     KV CACHE 量化",8.9,INK,B)
        d.text(WIDTH,35.2,self.group,9,SEA,B,"right")
        d.line(0,44,WIDTH,44,LIGHT,.85)
        y=top
        for h,fn,m,w in self.blocks:
            y+=scale*m+unit*w
            fn(Drawing(c,X,H-y))
            y+=h
        d.line(0,786,WIDTH,786,LIGHT,.85)
        d.text(0,801,self.source,8,GRAY,limit=507)
        d.text(0,820,"Qwen3-4B     /     RTX 4090 D     /     "+self.doc.label,8.4,GRAY,B)
        d.text(WIDTH,820,f"{self.num:02d}   /   {self.doc.pages:02d}",9.1,SEA,B,"right")
        self.doc.md.append("\n\n".join(self.md)+"\n\n数据与依据　"+self.source)
        c.showPage()


class Document:
    def __init__(self,file,title,label,n):
        self.file=file
        self.label=label
        self.pages=n
        self.md=[]
        self.c=canvas.Canvas(str(HOME/(file+".pdf")),pagesize=A4,invariant=1)
        self.c.setTitle(title)
        self.c.setAuthor("算法分析与设计 · 实验 01 · 报告组")
        self.c.setCreator("算法分析与设计 · 实验 01")
        self.c.setSubject("Qwen3-4B 的 FP8 量化、SDPA 与固定 4 GiB vLLM 服务对照")


    def page(self,group,source):
        return Page(self,len(self.md)+1,group,source)

    def save(self):
        check(len(self.md)==self.pages,self.file+" 页数")
        self.c.save()
        (HOME/(self.file+".md")).write_text("\n\n---\n\n".join(self.md)+"\n",encoding="utf-8")


def proposal():
    doc=Document("Proposal","FP8 KV Cache 量化 | 研究提案与测量计划","研究提案",1)
    p=doc.page("研究提案与测量计划","依据　topics/01-kv-quantization.md、workflow.md、member2_1215/01-smoke.json 和服务启动配置。")
    p.title("FP8 KV Cache 量化的精度与代价","KV 载荷接近减半时，Attention 误差有多大？读取和生成会更快吗？",22)
    p.p("本提案按项目现有记录整理。小组实现 quantize 与 dequantize，分别处理 K、V。课程驱动负责提取真实层张量、保留 BF16 参照、计时和写入 JSON。服务侧独立使用 vLLM 官方实现。")
    p.h("可证伪的预期")
    p.table(["比较","预期与判定"],[
        ["H1   量化格式","相同长度、层和粒度下，E4M3FN 的 Attention 相对 L2 在 18 对中均低于 E5M2。"],
        ["H2   缩放粒度","逐头在两种格式下均比逐张量更准。任一条件的 Attention 误差不降即可否证。"],
        ["H3   本地读取","显式恢复有额外开销。各条件完整读取的 CUDA 中位数预计均高于 BF16。"],
        ["H4   服务","固定 4 GiB 后容量增至 2 倍。另检验三种长度的 TTFT 和 TPOT 是否均降低。"]
    ],[92,418],"ll",9.05,22)
    p.h("测量矩阵与基线")
    p.table(["阶段","控制变量与工作量","记录"],[
        ["CPU","全零、小值和大值三个头，两种格式 × 两种粒度","码值、Scale、变零与裁剪"],
        ["GPU 试跑","64 Token，第 0 层，末 4 个 Query，E4M3FN，1 轮","只验正确性，隔离试跑耗时"],
        ["GPU 正式","512 / 2048 / 4096 Token × 层 0 / 18 / 35 × 三条路径","每阶段预热 3 轮，正式 3 轮"],
        ["vLLM","BF16 与 FP8 E4M3，各复用 3 条输入，串行输出 64 Token","各预热 1 轮，再测 3 轮"]
    ],[66,298,146],"lll",9.05,22)
    p.p("固定 RTX 4090 D、BF16 权重、种子 42、单请求和因果掩码。先测 E4M3FN，再同条件核验 E5M2。BF16 直接执行 SDPA，FP8 显式恢复后执行 SDPA。读取只固定形状与 Q。分列写入、恢复、完整读取和副本命中，记录 CUDA Event、同步墙钟和分配峰值。服务固定块长 16、最大长度 4608、TP=1，关闭 APC。",9.75)
    p.h("正确性、预算与风险")
    p.p("E4M3FN 逐张量缩放时，峰值 60 会使小头的 0.0001 舍入为零。逐头应恢复该值。正式 K、V 相对 L2 上限分别按格式取 10%（E4M3FN）或 20%（E5M2），Attention 均取 50%。非有限或超限条件保留原值，排除其计时。",9.75)
    p.p("2 号的 64 Token 试跑共 6.67 秒，其中逐张量单格 wall_s 为 0.08934 秒。按 54 格 × 3 轮 × 0.08934 秒粗估，约 14.5 秒。该估计仅用于排期，未计模型加载与长序列影响，也未拆分预热等固定开销。15～20 GPU 小时配额优先保障正式矩阵、服务冷启动和重试。遇到编译失败或显存不足，保留日志，统一后端后两侧重测。",9.75)
    p.h("分工与交付")
    p.p("1 号实现量化，2 号测本地矩阵，3 号测服务，4 号独立测试和复算。5 号核对原始记录，交付分析脚本、图表与报告。6 号用三头算例和可复算指标展示。各组保留配置、输入、失败样本和逐轮结果。",9.75)
    p.render()
    doc.save()



def overview(doc):
    p=doc.page("01   研究问题与主要发现","数据版本　Highsun/KV-Cache-Quantization @ edd592a   /   GPU 测量 2026-12-15   /   报告整理 2026-12-20")
    p.title("FP8 KV Cache 量化实验报告","Qwen3-4B 的单层误差、存储与 vLLM 服务时延",25)
    p.p("生成新 Token 时，模型会反复读取先前各位置的键（K）和值（V）。把每个元素从 2 字节压到 1 字节，能在相同显存预算下保留更多上下文，但读取时还要处理缩放与类型转换。本实验分别测量这种取舍在单层算子和完整服务中的表现。",11)
    p.h("主要发现")
    p.p("4096 Token 时，单层 BF16 的 K/V 共占 16 MiB。改用 FP8 逐头量化后，码值占 8 MiB，另需 64 B 保存缩放因子。vLLM 的 4 GiB 缓存池可容纳的 Token 从 29,120 增至 58,240。",10.8)
    p.p("本地 36 个 FP8 条件均通过误差筛查，但显式反量化再执行 Attention 的 CUDA 耗时中位数均高于各自的 BF16 基线。服务侧采用另一条读取路径。4096 Token 时，首 Token 延迟降低 2.11%，后续每 Token 延迟降低 3.08%。512 Token 时，首 Token 延迟上升 4.61%。",10.8)
    p.h("对照结果如何回答研究问题")
    p.table(["检验项","判定","关键证据","详见"],[
        ["H1   E4M3FN 误差更低","支持","18 对条件中，K、V 和 Attention 误差均较低。","第 4 页"],
        ["H2   逐头总能改善精度","否证","Attention 只在 8/18 对中改善，其余 10 对上升。","第 4 页"],
        ["H3   显式恢复增加耗时","支持","完整读取的 CUDA 耗时为基线的 1.39～2.27 倍。","第 6 页"],
        ["H4a  容量增至 2 倍","支持","缓存容量为原来的 2 倍，实际并发能力未测。","第 7 页"],
        ["H4b  服务时延全面降低","否证","三种长度的 TPOT 均降低，短输入的 TTFT 上升。","第 7 页"]
    ],[133,43,286,48],"lclc",9.35,28)
    p.call("如何选择格式与粒度","在这组输入上，优先选择 E4M3FN。若重视九个条件中最大的 Attention 误差，逐头把最大值从 6.76% 降至 6.26%。若关心某个固定层和长度，应核对该条件，因为逐张量可能更准。")
    p.h("证据范围")
    p.p("本报告从 2 号和 3 号保存的逐轮 JSON、启动日志重新计算指标，并与 4 号的测试和复核记录交叉核对。报告组没有重新运行 GPU。研究假设按已有方案整理，结果描述限于本次设备、输入和后端。",10.3)
    p.links([("项目快照",REF),("实验契约",REPO+"/blob/"+COMMIT+"/topics/01-kv-quantization.md"),
             ("复核记录",REF+"/review4"),("官方量化说明",VLLM)])
    p.render()


def algorithm(doc):
    p=doc.page("02   实现与边界验证","实现　src/inference_labs/lab01_quant.py   /   证据　review4/three_heads.json、test_boundaries.py、tests.log")
    p.title("缩放粒度如何影响舍入","三个幅度不同的头，可以直接展示小值何时会变成零。")
    p.h("写入 FP8，按需恢复 BF16")
    p.p("本组用 quantize 写入 FP8 码值，用 dequantize 恢复 K 和 V。两者形状均为 [Hkv, T, D]，分别计算缩放因子 s。逐张量对所有元素取绝对值最大值 a。逐头只沿 T 和 D 归约，得到 [Hkv, 1, 1]，从而让同一头的所有位置共享一个 s。两者都把 s 存成正的 FP32 数。")
    p.table(["操作","计算规则"],[
        ["确定范围","E4M3FN 的最大有限码值 M = 448，E5M2 的 M = 57,344。"],
        ["选取 Scale","若 a = 0，取 s = 1。否则 s = max(a / M, FP32 最小正正规数)。"],
        ["量化写入","用 FP32 计算 x / s，裁剪至 [−M, M]，再转换为指定 FP8 类型并舍入。"],
        ["反量化读取","将码值转回 FP32，按对应的头乘 s，再转成目标类型。原码值和 s 保持不变。"]
    ],[92,418],"ll",9.7,23)
    p.p("设单个张量有 N = Hkv × T × D 个元素。一次求峰值和一次逐元素转换都需要遍历张量，因此编码与解码的时间复杂度均为 O(N)。两种粒度各存 N 字节码值，Scale 分别占 4 B 和 4Hkv B。当前实现还会为中间结果分配线性规模的空间。")
    p.h("三头手算与 CPU 实测")
    p.p("单个 [3, 2, 2] 张量中，H0 全零，H1 为 [0.0001, −0.0002, 0.0001, 0]，H2 为 [30, −60, 30, 0]。用 E4M3FN 逐张量缩放时，0.0001 ÷ (60 / 448) ≈ 0.000747，低于最小正次正规数一半 0.000977，舍入为零。逐头用 0.0002 / 448 缩放，该数恰好映射到码值 224。")
    toy=checkset["review"]["toy"]
    p.table(["格式","粒度","H1 相对 L2","非零变零","显式裁剪","单张量存储"],[
        [r["format"].split("_")[-1].upper(),GNAME[r["grain"]],f"{100*r['relative_l2_per_head'][1]:.3f}%",
         f"{r['underflow_nonzero']}/{r['nonzero_count']}",f"{r['explicit_clip']}/12",str(r["single_tensor_bytes"])+" B"]
        for r in toy],[86,70,96,85,84,89],"llrrrr",9.6,21.5,focus=(2,))
    p.note("非零变零以 6 个原非零值为分母，显式裁剪以全部 12 个元素为分母。H0、H2 均精确恢复。BF16 为 24 B。")
    p.h("22 项契约测试全部通过")
    p.p("4 号在 CPU 上运行 4 项公开测试和 18 项自选测试。NaN、无穷值、空维度、错误秩和非法 Scale 均按预期报错。非连续输入未被改写，更改码值符号后恢复值随之反号。公开测试要求全 10 输入的恢复误差不超过 10%。若错误地裁成 1，误差会达到 90%，该测试可以检出。2 号 GPU 环境跳过了 pytest，测试结论来自 4 号的独立日志。")
    p.render()


def methods(doc):
    p=doc.page("03   实验设计与验收","原始文件　results/member2_1215/ 下的 01-smoke.json、01-local.json、01-local-e5m2.json、environment.txt")
    p.title("同层对照与服务对照","单层实验检验自主实现，服务实验检验官方后端。两者各用自己的 BF16 基线。",22)
    p.h("输入、模型和设备")
    p.p("两组使用 Qwen3-4B 的 BF16 权重与 RTX 4090 D，驱动 580.105.08，Python 3.12.3。记录的模型版本为 1cfa9a7208912126459214e8b04321603b3df60c。加载路径指向本地目录，权重文件未做独立哈希验证。")
    p.table(["项目","本地算子","HTTP 服务"],[
        ["软件","PyTorch 2.8.0+cu128，Transformers 4.57.3","vLLM 0.32.0，PyTorch 2.13.0，Triton 3.7.1"],
        ["计算路径","BF16 SDPA 或 FP8 恢复后 SDPA","TRITON_ATTN，BF16 或 FP8 E4M3 KV"],
        ["比较单位","同一格式文件、长度和层号","同一输入和 64 Token 输出预算，串行"],
        ["预热与采样","每阶段预热 3 轮，正式 3 轮","每条请求全预算预热 1 轮，正式 3 轮"],
        ["统计范围","每份 27 个条件，合计 36 个 FP8 条件","两配置 × 三种长度 × 三轮，共 18 次"]
    ],[77,217,216],"lll",9.05,23)
    p.p("每个长度都从种子 42 重新生成 [1000, 12000) 内的整数 Token ID。两种格式和两组服务的输入一致，短序列也是长序列的前缀。提示来自合成 ID，Q/K/V 来自真实模型前向。各长度只有一条输入，三轮是同一输入上的重复计时。")
    p.h("从试跑到正式矩阵")
    p.p("64 Token、第 0 层的 E4M3FN 试跑中，逐张量 K、V、Attention 相对 L2 分别为 2.4635%、2.6346%、3.3625%，逐头为 2.4188%、2.6337%、3.3710%。两种粒度均通过。试跑只用于检查正确性。")
    p.p("从 36 层中取第 0、18、35 层，长度为 512、2048、4096 Token。截取末尾 4 个 Query，Q 为 [32, 4, 128]，K、V 为 [8, T, 128]。参考路径把每个 KV 头扩展给 4 个 Q 头，并按 Query 的绝对位置施加因果掩码。")
    p.h("先判定误差，再比较时间")
    p.p("对 K、V 和 Attention 输出分别计算相对 L2，即差值的 L2 范数除以参考范数与 1e-12 的较大值。E5M2 的尾数位更少，课程将 K、V 上限由 10% 放宽至 20%。Attention 对分数变化敏感，两种格式均按 50% 筛查。36 个 FP8 条件均通过。E4M3FN 的 K、V 最大误差分别为 2.715%、2.705%，E5M2 为 5.436%、5.377%。这些阈值用于发现实现错误，不能保证生成质量。")
    p.call("正确性和计时使用不同的输入规则","误差计算固定原始 Q/K/V。正式读取前，驱动在计时外随机翻转部分 FP8 码值的符号，防止沿用上一轮的恢复结果。BF16 仍读原始值，因此只能比较相同形状、相同 Q 的路径耗时。",PALE,BLUE)
    p.render()


def errorpage(doc):
    p=doc.page("04   数值误差","原始证据　两份正式 JSON 的 cases[].error_norms   /   复算明细　tables/error_norms.csv 和 tables/by_variant.csv")
    p.title("格式的影响比粒度更一致","同条件的 18 对比较中，E4M3FN 的 K、V 和 Attention 误差全部低于 E5M2。")
    p.fig("01_attention","图 1　Attention 输出相对 L2 误差（%）",
          "来源　01-local.json 和 01-local-e5m2.json。每个条件只计算一次误差，三轮计时不作为重复误差样本。")
    p.h("逐头缩放在哪些条件下有帮助")
    body=[]
    for r in rows("by_variant"):
        pct=lambda k:f"{100*float(r[k]):.3f}%"
        body.append([r["format"],GNAME[r["variant"]],pct("k_rel_l2_median"),pct("v_rel_l2_median"),
                     pct("attention_rel_l2_median"),pct("attention_rel_l2_min")+" ～ "+pct("attention_rel_l2_max")])
    p.table(["格式","粒度","K 中位数","V 中位数","Attention 中位数","Attention 范围"],
            body,[70,60,75,74,104,127],"llrrrr",9.35,23,focus=(4,))
    p.note("每行含 3 个长度 × 3 层，共 9 个条件。范围取各组最小值和最大值。最大 E5M2 误差位于 4096 Token、第 0 层。")
    p.p("与逐张量相比，逐头让 E4M3FN 的 K、V、Attention 误差分别在 6、4、5 个条件下降，E5M2 则分别为 6、5、3 个。E4M3FN 在 2048 Token、第 18 层的 Attention 误差从 5.92% 降至 4.59%，但在 4096 Token、第 35 层从 3.84% 升至 5.62%。")
    p.call("为什么 K、V 都更准，Attention 仍可能变差","E5M2 在 2048 Token、第 18 层由逐张量改为逐头时，K 误差从 5.385% 降至 5.329%，V 从 5.280% 降至 5.259%，Attention 却从 7.955% 升至 9.210%。K 的扰动沿 Q 投影后改变 softmax 权重，V 的扰动又按这些权重累积。整张量范数无法描述误差的方向和位置。")
    p.p("E4M3FN 有 3 个尾数位，E5M2 用其中 1 位扩展指数范围。按峰值缩放可让大值落在可表示范围内，多一个尾数位有助于减小正常范围内的舍入误差。三头手算也说明，幅度相差极大时，更宽的指数范围仍有价值。真实层未记录各头峰值，无法检验幅度差异与逐头收益的相关性。")
    p.render()



def memory(doc):
    p=doc.page("05   存储与显存","来源　两份正式 JSON 的 stored_bytes、cached_bf16_stored_bytes 和逐轮分配值   /   tables/storage.csv、stages.csv")
    p.title("常驻载荷减半，读取峰值仍会上升","4096 Token 下，FP8 逐头只需 8 MiB 加 64 B。若同时保留恢复副本，则需 24 MiB 加 64 B。")
    p.h("单层存储量如何计算")
    p.p("K、V 合计 2 × 8 × T × 128 = 2048T 个元素。BF16 每元素 2 B，FP8 每元素 1 B。两种 FP8 格式的码长相同。逐张量保存 2 个 FP32 Scale，逐头保存 16 个，后者每层只多 56 B。")
    data=[]
    for t in LENGTHS:
        a,b=[pick(storage,format="E4M3FN",variant=g,length=t,layer=35) for g in GRAINS]
        data.append([str(t),f"{int(a['bf16_bytes']):,}",f"{int(a['stored_bytes']):,}",
                     f"{float(a['saving_pct']):.5f}%",f"{int(b['stored_bytes']):,}",
                     f"{float(b['saving_pct']):.5f}%"])
    p.table(["Token","BF16（B）","逐张量（B）","节省率","逐头（B）","节省率"],data,
            [59,94,94,86,91,86],"lrrrrr",9.55,24,focus=(3,5))
    p.note("节省率 = 1 − FP8 字节数 / 同层 BF16 字节数。FP8 已含 Scale，三层结果一致。1 MiB = 1,048,576 B。")
    p.fig("02_storage","图 2　保留恢复副本会改变存储结论",
          "来源　01-local.json，4096-layer-35-head 与同层 BF16。cached_bf16_stored_bytes 同时计入两份载荷。")
    p.h("读取期间的新增分配")
    stats=[]
    for g,s,n in [("bf16","attention","BF16 直接读取"),("head","encode","FP8 写入"),
                  ("head","decode","FP8 反量化"),("head",FULL,"FP8 完整读取"),("head",HIT,"恢复副本命中")]:
        a=pick(stages,format="E4M3FN",variant=g,length=4096,layer=35,stage=s)
        stats.append([n,s,f"{float(a['extra_bytes_median'])/2**20:.3f}",f"{float(a['cuda_ms_median']):.4f}",
                      f"{float(a['wall_ms_median']):.4f}"])
    p.table(["第 35 层","阶段字段","新增峰值 MiB","CUDA ms","wall ms"],stats,
            [100,160,93,81,76],"llrrr",9.25,20.8,focus=(2,))
    p.note("4096 Token，E4M3FN 逐头与该文件 BF16。按轮做 peak_allocated_bytes − allocated_before_bytes，再取 3 轮中位数。")
    p.p("完整读取的新增峰值比直接读取高 16 MiB，与一对恢复后的 BF16 张量大小一致。教师驱动还会把 8 个 KV 头扩展到 32 个 Q 头。峰值含返回张量和中间分配，不能当作纯工作区或整卡占用。")
    p.render()


def speed(doc):
    p=doc.page("06   本地阶段计时","来源　01-local.json、01-local-e5m2.json   /   逐轮值与范围　tables/local_rounds.csv、stages.csv、read_ratios.csv")
    p.title("显式反量化增加了读取耗时","36 组同形状比较中，FP8 完整读取的 CUDA 和同步墙钟中位数均高于 BF16。")
    p.fig("03_time","图 3　FP8 完整读取耗时 / BF16 直接读取耗时",
          "同一文件、长度和层内，分别取两条路径的 3 轮中位数后求比。每行 9 个比值，横线表示全距。大于 1 表示更慢。")
    p.h("各阶段用时")
    data=[]
    for fmt in FILES:
        for t in LENGTHS:
            def pair(g,s):
                r=pick(bylen,format=fmt,length=t,variant=g,stage=s)
                return f"{float(r['cuda_ms_median']):.3f} / {float(r['wall_ms_median']):.3f}"
            for g in GRAINS:
                data.append([fmt,str(t),GNAME[g],pair("bf16","attention"),pair(g,"encode"),
                             pair(g,"decode"),pair(g,HIT),pair(g,FULL)])
    p.table(["格式","Token","粒度","BF16 直接","FP8 写入","反量化","副本命中","完整读取"],data,
            [51,42,42,75,75,75,75,75],"lclccccc",8.55,18.3,focus=(7,),bands=2)
    p.note("每格为 CUDA Event / 同步墙钟（ms）。先对每层 3 轮取中位数，再取 3 层中位数。同一格式与长度共用 BF16 基线。")
    p.p("两个文件共有 378 条必测记录，以及 108 条副本命中记录。完整读取直接测量 decode_then_attention。写入发生在保存缓存时，副本命中则跳过恢复。两者都不计入完整读取。独立阶段的中位数不能直接相加来估计合并路径。",10.1)
    p.p("以 4096 Token、第 35 层的 CUDA 计时为例，E4M3FN 逐头完整读取为 0.6327 ms，直接读取为 0.4110 ms。恢复需要读取码值、执行转换与缩放、写回 BF16 张量，再由 SDPA 读取。当前实现没有节省这部分工作，也没有内核级证据能把差值分摊给每个步骤。",10.1)
    p.p("所有正式轮次均保留。例如 E4M3FN 文件中 512 Token、第 18 层的 BF16 CUDA 时间为 0.2255、0.3238、0.3450 ms。三次重复能展示波动，不足以判断两种粒度间微小的速度差是否稳定。",10.1)
    p.render()


def serving(doc):
    p=doc.page("07   vLLM 服务对照","证据　results/service-run-dv6hinpb/ 下的 bf16.log 第 45 行、fp8.log 第 46 行、bf16.json 与 fp8.json")
    p.title("缓存容量翻倍，时延变化取决于输入长度","固定 4 GiB 缓存池，BF16 可容纳 29,120 Token，FP8 E4M3 可容纳 58,240 Token。",21)
    p.p("两次启动只改变 KV 类型，分别为 auto 和 fp8_e4m3。块长为 16，最大序列长度 4608，张量并行度 1，关闭前缀缓存与推测解码。容量对应 1,820 和 3,640 个块。服务按单请求串行测量，因此不能从块数推算实际并发吞吐。")
    p.fig("04_service","图 4　FP8 相对 BF16 的时延变化",
          "来源　service-run-dv6hinpb/{bf16,fp8}.json，samples 第 1～3 轮。变化率 = FP8 中位数 / BF16 中位数 − 1。")
    p.h("每次请求都生成 64 个 Token")
    body=[]
    for t in LENGTHS:
        for label in ("bf16","fp8"):
            r=pick(services,length=t,label=label)
            def span(k):
                v=[float(r[k+"_"+s]) for s in ("median","min","max")]
                return [f"{v[0]:.4f}",f"{v[1]:.4f} ～ {v[2]:.4f}"]
            body.append([t,label.upper(),*span("ttft_ms"),*span("tpot_ms")])
    p.table(["输入","KV 类型","TTFT 中位数","TTFT 范围","TPOT 中位数","TPOT 范围"],
            body,[51,56,83,124,89,107],"llrrrr",9.0,20.4,focus=(2,4),bands=2)
    p.note("首 Token 延迟 TTFT 单位为 ms，后续每 Token 延迟 TPOT 单位为 ms/Token。每行 n = 3，范围为最小值至最大值。")
    p.p("18 轮输入 ID 与原始请求逐项相同，实际计算的输入 Token 数也与请求长度相等。temperature=0，ignore_eos=true，首包均含 1 个 Token。512、2048、4096 Token 下，每轮两组输出在 64 个位置中分别有 12、41、0 个位置的 ID 相同。生成轨迹会因早期分歧而改变，这些计数不能衡量语义质量。",10.1)
    p.h("为何服务与单层计时的方向不同")
    p.p("TRITON_ATTN 在读取缓存的注意力路径内处理 FP8 转换与缩放，未调用本组显式恢复函数。按官方文档与无校准配置推断，K、V 默认使用标量 1.0。日志未打印逐层 Scale，服务也未测试逐头校准。",10.1)
    p.p("长输入下读取更少的 KV 字节可能有益。HTTP 时延还包括前向、调度、采样和传输。未测带宽，且先测 FP8 再测 BF16，无法排除顺序影响。现有结果只支持本次串行请求的描述性比较。",10.1)
    p.render()


def evidence(doc):
    p=doc.page("08   独立复算与局限","复核依据　review4/audit.json、recalculation.md、errors.csv、service_rounds.csv、复现说明.md   /   快照 edd592a")
    p.title("从原始记录复算两项结果","本地误差从范数计算，服务时延从输出包的时间戳计算。")
    p.h("复算一　4096 Token、第 35 层的 Attention 误差")
    r=pick(detail,file="01-local.json",case="4096-layer-35-head",metric="attention_rel_l2")
    p.p("在 results/member2_1215/01-local.json 中按 id 找到 4096-layer-35-head，读取 error_norms.attention_rel_l2 的 diff_norm 与 reference_norm。该条件使用 E4M3FN 逐头缩放。")
    p.call("与 4 号独立复算记录一致",
           f"{r['diff_norm']} ÷ {r['reference_norm']} = {float(r['recomputed']):.10f}，即 {100*float(r['recomputed']):.6f}%。该值低于 50% 筛查上限。两份正式文件的 108 项误差和 18 轮服务 TPOT 均与 4 号明细一致。")
    p.h("复算二　4096 Token 的服务 TPOT")
    p.p("打开 results/service-run-dv6hinpb/fp8.json，取 cases[2].samples[1].request。从请求发出到首个非空包的 TTFT 为 317.582443 ms，末包时间为 901.303157 ms。后续每 Token 延迟按首末包间隔除以首批之后的输出数计算。")
    rows2=[]
    for lab in ["bf16","fp8"]:
        vals=[float(pick(rounds,label=lab,length=4096,repeat=i)["tpot_ms"]) for i in range(1,4)]
        rows2.append([lab.upper(),*[f"{x:.6f}" for x in vals],
                      f"{float(pick(services,label=lab,length=4096)['tpot_ms_median']):.6f}"])
    p.table(["KV 类型","第 1 轮","第 2 轮","第 3 轮","中位数（ms/Token）"],rows2,
            [80,96,96,96,142],"lrrrr",9.5,23,focus=(4,))
    p.p("第 2 轮为 (901.303157 − 317.582443) ÷ (64 − 1) ≈ 9.265408 ms/Token。以 BF16 的三轮中位数为分母，(9.265408 ÷ 9.560103 − 1) × 100% ≈ −3.08%。",10)
    p.h("失败记录与未验收范围")
    p.p("首轮默认后端在编译 FlashInfer FP8 预填充时遇到 CUDA 编译器与头文件不兼容，见 service-run-fcb8z8h3/fp8.log 第 153 行。该目录只有 BF16 完成，整组排除。随后两侧统一使用 Triton，并关闭 FlashInfer 采样器后重新测量。更早的 Ninja 路径和采样编译问题仅有组员记录。",10)
    p.p("4 号存档的 449 项检查全部通过。本次另核对了 5 份数据文件及 3 份执行源码的哈希。仍未独立验收权重文件、逐层运行时 Scale、并发吞吐和生成质量。若要判断延迟优势能否推广，应使用多条独立提示，交替启动两种配置并增加重复轮数。",10)
    p.h("复核入口与资料")
    p.p("在仓库根目录运行 python report5/analysis/analyze.py。该脚本仅读取原始证据，按条件重建 CSV 和核对记录，无需 GPU。作图、重新排版与证据路径见 report5/README.md。",9.75)
    p.links([("本地原始数据",REF+"/results/member2_1215"),
             ("服务日志与样本",REF+"/results/service-run-dv6hinpb"),
             ("vLLM 0.32.0 量化文档",VLLM),("Triton 注意力源码",CODE)])
    p.render()


def main():
    install_fonts()
    # 防止把这一版文字结论误配给别的输入或配置。
    check(checkset["service"]["capacity_tokens"]=={"bf16":29120,"fp8":58240}
          and checkset["service"]["first_to_last"]==["fp8","bf16"]
          and checkset["rows"]["local_rounds"]==486
          and checkset["rows"]["service_rounds"]==18, "固定版报告的数据版本")
    proposal()
    doc=Document("Report","FP8 KV Cache 量化实验报告","实验报告",8)
    for section in [overview,algorithm,methods,errorpage,memory,speed,serving,evidence]:
        section(doc)
    doc.save()


if __name__=="__main__":
    main()
