"""报告内使用矢量图。另输出独立 PDF，若可用 pdftoppm 则同时生成 PNG。"""
import csv
import os
import shutil
import subprocess
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from analyze import HOME, FILES, LAYERS, LENGTHS, GRAINS, FULL, HIT

INK="#10283C"
TEXT="#20394A"
GRAY="#4E6575"
LIGHT="#D2E0E6"
PALE="#F0F5F7"
SEA="#006E69"
BLUE="#245484"
ORANGE="#B74C24"
WHITE="#FFFFFF"
MINT="#E5F4F0"
WIDTH=510
GNAME={"head":"逐头","tensor":"逐张量","bf16":"BF16"}


def install_fonts():
    candidates = [
        ("C:/Windows/Fonts/msyh.ttc","C:/Windows/Fonts/msyhbd.ttc"),
        ("C:/Windows/Fonts/Deng.ttf","C:/Windows/Fonts/Dengb.ttf"),
        ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",)*2,
        ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf",)*2]
    if os.getenv("KV_FONT"):
        candidates.insert(0,(os.environ["KV_FONT"],os.getenv("KV_BOLD",os.environ["KV_FONT"])))
    for a,b in candidates:
        if all(Path(x).is_file() for x in (a,b)):
            pdfmetrics.registerFont(TTFont("SansCN",a))
            pdfmetrics.registerFont(TTFont("BoldCN",b))
            return
    raise RuntimeError("请通过 KV_FONT 和 KV_BOLD 指定简体中文 TrueType 字体。")


def rows(name):
    with (HOME/"tables"/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pick(data, **conditions):
    match = [r for r in data if all(r[k]==str(v) for k,v in conditions.items())]
    if len(match)!=1:
        raise ValueError(conditions)
    return match[0]


def size(s,pt,font="SansCN"):
    return pdfmetrics.stringWidth(str(s),font,pt)


class Drawing:
    def __init__(self,c,x,y):
        self.c,self.x,self.y=c,x,y

    def rect(self,x,y,w,h,color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(self.x+x,self.y-y-h,w,h,fill=1,stroke=0)

    def line(self,x1,y1,x2,y2,color=LIGHT,weight=.6):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(weight)
        self.c.line(self.x+x1,self.y-y1,self.x+x2,self.y-y2)

    def dot(self,x,y,r,color):
        self.c.setFillColor(HexColor(color))
        self.c.circle(self.x+x,self.y-y,r,fill=1,stroke=0)

    def text(self,x,y,s,pt=10,color=TEXT,font="SansCN",align="left",limit=None):
        s=str(s)
        if limit and size(s,pt,font)>limit+.2:
            raise ValueError(f"文字宽度 {size(s,pt,font):.1f} > {limit:.1f}：{s}")
        self.c.setFont(font,pt)
        self.c.setFillColor(HexColor(color))
        fn={"center":self.c.drawCentredString,"right":self.c.drawRightString,
            "left":self.c.drawString}[align]
        fn(self.x+x,self.y-y,s)


def heat(d):
    data=rows("errors")
    # 所有格式与粒度共用 0% 至 18% 的连续色阶。
    def color(v):
        low=(240,248,247)
        high=(13,65,101)
        return "#%02x%02x%02x"%tuple(round(a+(b-a)*min(max(v/18,0),1)) for a,b in zip(low,high))
    x,w=102,44
    for j,t in enumerate(LENGTHS):
        a=x+j*138
        d.text(a+65,12,f"{t} Token",10,INK,"BoldCN","center")
        d.line(a,18,a+130,18,GRAY,.65)
        for i,l in enumerate(LAYERS):
            d.text(a+21+i*w,31,f"第 {l} 层",8.6,GRAY,"SansCN","center")
    d.text(0,31,"格式 / 粒度",9,GRAY)
    for k,(fmt,g) in enumerate((f,g) for f in FILES for g in GRAINS):
        y=37+k*27+(4 if k>=2 else 0)
        d.text(0,y+16.6,fmt,9.2,INK,"BoldCN")
        d.text(54,y+16.6,GNAME[g],9.1,GRAY)
        for j,t in enumerate(LENGTHS):
            for i,l in enumerate(LAYERS):
                v=100*float(pick(data,format=fmt,length=t,layer=l,variant=g)["attention_rel_l2"])
                a=x+138*j+w*i
                d.rect(a,y,42,25,color(v))
                d.text(a+21,y+16.5,f"{v:.2f}",10,WHITE if v>=9.6 else INK,"BoldCN","center")
    d.text(0,166,"相对 L2 误差（%）",8.8,GRAY)
    for i in range(90):
        d.rect(103+i*1.62,157,1.68,8,color(18*i/89))
    for v in (0,6,12,18):
        d.text(103+v*8.1,177,v,8,GRAY,"SansCN","center")
    d.text(WIDTH,166,"颜色越深，误差越大。每格一次正确性检查。",8.5,GRAY,"SansCN","right")


def resident(d):
    data=rows("storage")
    def get(g):
        return pick(data,format="E4M3FN",length=4096,layer=35,variant=g)
    r=get("head")
    bf=int(get("bf16")["stored_bytes"])/2**20
    fv=int(r["stored_bytes"])/2**20
    both=int(r["cached_bf16_stored_bytes"])/2**20
    for j,(label,v,suffix) in enumerate([("BF16 原始 K/V",bf,"16 MiB"),
            ("FP8 逐头",fv,"8 MiB + 64 B"),("FP8 与恢复副本",both,"24 MiB + 64 B")]):
        y=5+30*j
        d.text(0,y+13.7,label,9.4,TEXT)
        d.rect(98,y,12*v,19,BLUE if j==0 else SEA)
        if j==2:
            d.rect(98+12*fv,y,12*bf,19,BLUE)
        d.text(105+12*v,y+13.7,suffix,9.2,INK,"BoldCN")
    d.rect(98,97,10,8,BLUE)
    d.text(113,105,"BF16 张量",8.7,GRAY)
    d.rect(198,97,10,8,SEA)
    d.text(213,105,"FP8 码与 Scale",8.7,GRAY)
    d.text(510,105,"同一层 K 与 V 合计",8.5,GRAY,"SansCN","right")


def timeplot(d):
    data=rows("by_variant")
    def pos(v):
        return 112+(v-1)*210
    for value in [1,1.25,1.5,1.75,2,2.25]:
        x=pos(value)
        d.line(x,21,x,119,GRAY if value==1 else LIGHT,.85 if value==1 else .5)
        d.text(x,133,f"{value:g}×",8.2,GRAY,"SansCN","center")
    d.text(0,11,"格式 / 粒度",8.7,GRAY)
    d.text(112,11,"BF16 基线",8.7,GRAY)
    for i,(m,c,title) in enumerate([("cuda_ms",SEA,"CUDA"), ("wall_ms",ORANGE,"wall")]):
        x=423+60*i
        d.dot(x-22,8,2.6,c)
        d.text(x,11,title,8.6,c,"BoldCN","center")
    for i,r in enumerate(data):
        y=31+i*25
        d.text(0,y+4,r["format"],9.3,INK,"BoldCN")
        d.text(54,y+4,GNAME[r["variant"]],9.1,GRAY)
        for j,(m,c) in enumerate([("cuda_ms",SEA),("wall_ms",ORANGE)]):
            lo,mid,hi=[float(r[m+"_ratio_"+k]) for k in ("min","median","max")]
            q=y-3.4+7*j
            d.line(pos(lo),q,pos(hi),q,c,1.15)
            for end in (lo,hi):
                d.line(pos(end),q-2,pos(end),q+2,c,1)
            d.dot(pos(mid),q,3,c)
            d.text(423+j*60,y+4,f"{mid:.3f}×",9,c,"BoldCN","center")
    d.text(WIDTH,133,"点为中位数，线为最小至最大值",8.3,GRAY,"SansCN","right")


def latency(d):
    data=rows("service_changes")
    for i,t in enumerate(LENGTHS):
        d.text(0,42+32*i,str(t),9.9,INK,"BoldCN")
    d.text(0,13,"输入 Token",8.7,GRAY)
    for j,(m,title) in enumerate([("ttft_ms_pct","首 Token 延迟 TTFT"),
                                   ("tpot_ms_pct","后续每 Token 延迟 TPOT")]):
        x0=157+j*226
        d.text(x0+9,13,title,9.6,INK,"BoldCN","center")
        for v in (-4,-2,0,2,4):
            px=x0+v*15
            d.line(px,22,px,113,GRAY if v==0 else LIGHT, .85 if v==0 else .55)
            d.text(px,126,str(v)+"%",8,GRAY,"SansCN","center")
        for i,t in enumerate(LENGTHS):
            val=float(pick(data,length=t)[m])
            y=29+i*32
            col=ORANGE if val>0 else SEA
            d.rect(x0+min(0,val*15),y,abs(val*15),17,col)
            d.text(x0+val*15+(4 if val>0 else -4),y+12.4,f"{val:+.2f}%",9.3,col,
                   "BoldCN","left" if val>0 else "right")


def prefix_cost(d):
    from retrieval import LABEL, HYBRID
    data = rows("retrieval")
    d.text(0, 11, "36 层缓存方案", 9.2, INK, "BoldCN")
    d.text(101, 11, "前缀占用（MiB）", 9.2, INK, "BoldCN")
    d.text(310, 11, "解码中位数（ms/Token）", 9.2, INK, "BoldCN")
    d.line(0, 17, WIDTH, 17)
    for i, m in enumerate(LABEL):
        r = pick(data, dataset="basic", T=4096, mode=m)
        y = 29 + 17*i + (4 if m in HYBRID else 0)
        color = BLUE if m == "bf16" else ORANGE if m in HYBRID else SEA
        if m == "recent":
            d.line(0, y-12, WIDTH, y-12)
        d.text(0, y+3.2, LABEL[m], 9.2, TEXT)
        for x, value, maximum in ((101, int(r["prefix_bytes"])/2**20, 600),
                                  (310, float(r["decode_ms_token_median"]), 55)):
            d.rect(x, y-3.7, 150, 7.4, PALE)
            d.rect(x, y-3.7, 150*value/maximum, 7.4, color)
            d.text(x+196, y+3.2, f"{value:.2f}", 9.3, color, "BoldCN", "right")


def block_kl(d):
    from retrieval import LABEL, HYBRID
    data = rows("retrieval")
    d.text(0, 12, "BF16 留块", 9.2, INK, "BoldCN")
    for i, (m, col) in enumerate(zip(HYBRID, (ORANGE, BLUE, SEA))):
        d.text(0, 38+30*i, LABEL[m], 9.5, col, "BoldCN")
    for j, t in enumerate((*LENGTHS, "all")):
        x = 68 + j*112
        d.text(x+49, 12, "合计 36 题" if t == "all" else f"{t} Token",
               9.5, INK, "BoldCN", "center")
        d.line(x, 18, x+98, 18, GRAY)
        for i, (m, col) in enumerate(zip(HYBRID, (ORANGE, BLUE, SEA))):
            value = 1000*float(pick(data, dataset="dense", T=t, mode=m)["kl"])
            y = 32+30*i
            d.text(x, y+1, f"{value:.3f}", 9.6, col, "BoldCN")
            d.rect(x, y+6, 98, 5, PALE)
            d.rect(x, y+6, value*98/24, 5, col)



FIGURES={
    "01_attention":(heat,181,"不同层与长度下的 Attention 输出误差",
        "01-local.json 与 01-local-e5m2.json  ·  原始 Q/K/V  ·  相对 L2（%）  ·  36 个条件"),
    "02_storage":(resident,111,"保留 BF16 恢复副本后的单层常驻载荷",
        "01-local.json  ·  4096 Token，第 35 层，E4M3FN 逐头  ·  字节数按张量形状与类型核算"),
    "03_time":(timeplot,139,"完整读取耗时与同文件 BF16 基线之比",
        "01-local.json 与 01-local-e5m2.json  ·  同形状  ·  每组 9 个条件，先取每阶段 3 轮中位数再求比"),
    "04_service":(latency,131,"FP8 相对 BF16 的服务时延变化",
        "service-run-dv6hinpb/{bf16,fp8}.json  ·  每格 3 轮中位数之比减 1  ·  负值表示更快"),
    "05_prefix": (prefix_cost, 163, "36 层前缀的占用与每步解码时间",
        "基础检索  ·  4096 Token  ·  每种方案 3 题  ·  两列各自从零起算，打包与打分单独计时"),
    "06_blocks": (block_kl, 110, "相同存储预算下，选块策略对预测分布的影响",
        "加测  ·  每种长度 12 题  ·  平均 KL（千分之一 nat），各列同一刻度，数值越小越接近 BF16")}


def export():
    install_fonts()
    folder=HOME/"figures"
    folder.mkdir(exist_ok=True)
    for name,(fn,h,title,note) in FIGURES.items():
        pdf=folder/(name+".pdf")
        height=h+90
        c=canvas.Canvas(str(pdf),pagesize=(WIDTH+48,height),invariant=1)
        c.setTitle(title)
        c.setAuthor("算法分析与设计 · 实验 01")
        d=Drawing(c,24,height)
        d.text(0,30,title,15,INK,"BoldCN")
        fn(Drawing(c,24,height-45))
        d.line(0,h+53,WIDTH,h+53)
        d.text(0,h+70,note,8.6,GRAY,limit=510)
        c.showPage()
        c.save()
        if shutil.which("pdftoppm"):
            subprocess.run(["pdftoppm","-r","260","-png","-singlefile",str(pdf),str(pdf.with_suffix(""))],
                           check=True)
        else:
            print("未找到 pdftoppm，已生成矢量 PDF。")


if __name__=="__main__":
    export()
