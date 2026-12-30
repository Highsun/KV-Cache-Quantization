"""同一份正文生成论文 PDF、可编辑 Word 和 Markdown。页内使用三线表，图题在图下。"""
import io
import os
import re
from pathlib import Path

from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT, WD_ROW_HEIGHT_RULE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from figures import Drawing, FIGURES, WIDTH

AW, AH = A4
W, TOP, END = 461, 65, 775
L = (AW-W)/2
STYLES = {
    # 字号、行高、段前距、西文字体、中文字体、对齐
    "title": (20, 32, 5, "TB", "Hei", "left"),
    "author": (12, 21, 8, "TR", "Kai", "left"),
    "aff": (9.5, 15, 2, "TR", "Song", "left"),
    "etitle": (13, 21, 14, "TB", "Hei", "left"),
    "abstract": (10, 15.6, 9, "TR", "Song", "justify"),
    "en": (9.8, 13.6, 7, "TR", "Song", "justify"),
    "kw": (9.5, 14, 2, "TR", "Song", "left"),
    "heading": (14, 23, 11, "TB", "Hei", "left"),
    "section": (11.5, 19, 7, "TB", "Hei", "left"),
    "para": (10.5, 16.2, 4, "TR", "Song", "justify"),
    "note": (9, 13, 4, "TR", "Song", "left"),
    "cap": (9.5, 14, 6, "TB", "Hei", "center"),
    "ecap": (9, 12, 0, "TR", "Song", "center"),
    "ref": (9, 12.5, 1, "TR", "Song", "left"),
}
EAST = {"Song":"宋体", "Hei":"黑体", "Kai":"楷体"}
WPS_FAMILIES = {"ShuS-SC.ttf": "书宋-简", "HYZhongJianHeiJ.ttf": "汉仪中简黑简",
                "HYKaiTiJ.ttf": "汉仪楷体简"}


def fonts():
    files = {"Song":"simsun.ttc", "Hei":"simhei.ttf", "Kai":"simkai.ttf",
             "TR":"times.ttf", "TB":"timesbd.ttf"}
    for name, file in files.items():
        default = Path("C:/Windows/Fonts")/file
        fallback = os.getenv("KV_BOLD" if name == "Hei" else "KV_FONT") if name in EAST else None
        path = os.getenv("KV_"+name.upper()) or (str(default) if default.is_file() else fallback)
        if not path:
            raise ValueError("请设置字体路径 KV_"+name.upper())
        pdfmetrics.registerFont(TTFont(name, path))
        # 使用 WPS 随附的中文字体时，让 Word 与 PDF 使用相同字形。
        if name in EAST and Path(path).name in WPS_FAMILIES:
            EAST[name] = WPS_FAMILIES[Path(path).name]


def el(name, **attrs):
    node = OxmlElement("w:"+name)
    for key, value in attrs.items():
        node.set(qn("w:"+key), str(value))
    return node


def wrun(p, text, size, latin="TR", cn="Song"):
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string("111111")
    run.bold = latin == "TB"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), EAST[cn])
    return run


def fmt(p, align, leading, before=0, after=0, indent=0):
    f = p.paragraph_format
    f.space_before, f.space_after = Pt(before), Pt(after)
    f.line_spacing = Pt(leading) if leading is not None else 1.0
    f.first_line_indent = Pt(indent)
    f.widow_control = False
    f.keep_with_next = False
    f.keep_together = False
    p.alignment = {"center":Align.CENTER, "left":Align.LEFT, "right":Align.RIGHT,
                   "justify":Align.JUSTIFY}[align]
    for tag in ("snapToGrid", "autoSpaceDE", "autoSpaceDN"):
        p._p.get_or_add_pPr().append(el(tag, val=0))


def parts(text, latin, cn):
    return [(a, latin if ord(a[0]) < 128 or a[0] in "−×÷±" else cn)
            for a in re.findall(r"[\x20-\x7e−×÷±]+|[^\x20-\x7e−×÷±]+", text)]


def length(text, size, latin, cn):
    return sum(pdfmetrics.stringWidth(part, font, size) for part, font in parts(text, latin, cn))


def wrap(text, width, size, latin, cn, indent):
    tokens = re.findall(r"（[^（）]{1,12}）[。，、]?|[A-Za-z0-9]+(?:[./_+%-][A-Za-z0-9]+)*%?|.", text)
    lines, current, w = [], "", indent
    for token in tokens:
        tw = length(token,size,latin,cn)
        if current and w+tw > width and token[0] not in "，。！？、）》”.,%)]":
            hold = current[-1] if current[-1] in "《（“[(" else ""
            lines.append((current[:-1] if hold else current).rstrip())
            current = hold
            w = length(current,size,latin,cn)
            if not current and token == " ":
                continue
        current += token
        w += tw
    return lines + [current.rstrip()]


class Paper:
    def __init__(self, home, title, author, *, proposal=False):
        fonts()
        self.home, self.title, self.author = home, title, author
        self.proposal = proposal
        self.label = "课程实验提案" if proposal else "课程实验报告"
        self.pages, self.blocks, self.md = [], [], []
        self.nt, self.nf = 0, 0

    def item(self, kind, text, prefix="", url=None):
        self.blocks.append((kind, text, prefix, url))
        self.md.append(prefix+text)

    def add(self,t):
        self.item("para",t)

    def heading(self,t):
        self.item("heading",t,"## ")

    def section(self,t):
        self.item("section",t,"### ")

    def note(self,t):
        self.item("note",t)

    def front(self,english,members,ab,kw,en,keys):
        self.item("title", self.title,"# ")
        self.item("author", self.author)
        # 首页署名不参与实验结果表的编号。
        self.tabular(["姓名", "学号", "主要分工"], members, [85, 73, 352], "ccl")
        self.item("abstract", "摘　要　"+ab)
        self.item("kw", "关键词　"+kw)
        self.item("etitle", english)
        self.item("aff", "Group 12, Algorithm Analysis and Design, Peking University")
        self.item("en", "Abstract   "+en)
        self.item("kw", "Key words   "+keys)

    def table(self, title, english, head, data, widths, align=""):
        self.nt += 1
        self.item("cap",f"表 {self.nt}　{title}")
        self.item("ecap",f"Table {self.nt}   {english}")
        self.tabular(head, data, widths, align)

    def tabular(self, head, data, widths, align):
        align = align or "l"+"c"*(len(head)-1)
        assert len(head)==len(align)==len(widths) and sum(widths)==WIDTH
        data = [[str(x) for x in r] for r in [head, *data]]
        self.blocks.append(("table",data,align,[W*x/WIDTH for x in widths]))
        def row(values):
            return "| "+" | ".join(values)+" |"
        self.md.append("\n".join([row(data[0]), row([":---" if a=="l" else ":---:" for a in align]),
                                  *map(row,data[1:])]))

    def figure(self, key, title, english):
        self.nf += 1
        self.blocks.append(("fig",key,None,None))
        self.md.append(f"![{title}](figures/{key}.png)")
        self.item("cap", f"图 {self.nf}　{title}")
        self.item("ecap", f"Fig. {self.nf}   {english}")

    def page(self):
        self.pages.append(self.blocks)
        self.blocks = []

    def references(self, refs):
        self.item("section","参考文献　References","## ")
        for i,(t,url) in enumerate(refs,1):
            self.blocks.append(("ref",f"[{i}]   {t}","",url))
            self.md.append(f"{i}. [{t}]({url})")

    def put(self, x, y, text, size, latin="TR", cn="Song", align="left", width=0):
        c = self.c
        w = length(text,size,latin,cn)
        if align == "center":
            x -= w/2
        if align == "right":
            x -= w
        if x < L-10 or x+w > L+W+11:
            raise ValueError((x,w,text))
        extra = max(0, width-w) if align == "justify" else 0
        # 一行用一个文本对象，保留复制、检索时的阅读顺序。
        ascii_line = text.isascii()
        gap = extra/max(1, text.count(" ") if ascii_line else len(text)-1)
        if gap > size*(.85 if ascii_line else .3):
            gap = 0
        obj = c.beginText(x, AH-y)
        for part, font in parts(text,latin,cn):
            obj.setFont(font,size)
            if ascii_line and gap:
                for token in re.findall(r" +|[^ ]+",part):
                    obj.setCharSpace(gap if token.startswith(" ") else 0)
                    obj.textOut(token)
            else:
                obj.setCharSpace(gap)
                obj.textOut(part)
        obj.setCharSpace(0)
        c.drawText(obj)
        if w > W+11:
            raise ValueError("行宽超限 "+text)

    def running(self, page):
        c = self.c
        c.setFillGray(.08)
        if page == 1:
            self.put(L,39,"算法分析与设计   "+self.label,9,"TR","Song")
            self.put(L,51,"Algorithm Analysis and Design    Experiment 01",8.5)
            self.put(L+W,39,"北京大学　2026 年 12 月",9,"TR","Song","right")
            self.put(L+W,51,"Qwen3-4B    /    RTX 4090 D",8.5,"TR","Song","right")
        else:
            txt = self.title if page%2 else self.author
            self.put(L+W/2,45,txt,9,"TR","Song","center")
            self.put(L+W if page%2 else L,45,str(page),10,"TR","Song","right" if page%2 else "left")
        c.setLineWidth(.55)
        c.line(L,AH-56,L+W,AH-56)

    def measure(self, page, factor):
        measured = []
        for i,(kind,data,meta,opt) in enumerate(page):
            if kind == "table":
                pts = 9 if len(meta)<8 else 8.35
                for j,row in enumerate(data):
                    for text,width in zip(row,opt,strict=True):
                        pts = min(pts, (width-6)/max(.01, length(text,1,"TB" if not j else "TR",
                                                                  "Hei" if not j else "Song")))
                rh = (17 if len(meta)<8 else 15.4)*factor
                if pts < 7.45:
                    raise ValueError((data[0],pts))
                measured.append((kind,data,meta,opt,4, len(data)*rh+3, pts, rh))
            elif kind == "fig":
                height = FIGURES[data][1]*W/WIDTH
                measured.append((kind,data,meta,opt,8,height,0,0))
            else:
                pt,lh,before,lat,cn,align = STYLES[kind]
                indent = pt*2 if kind=="para" else 0
                lines = wrap(data,W-4,pt,lat,cn,indent)
                lh *= factor
                measured.append((kind,data,lines,opt, before*factor if i else 0, len(lines)*lh,pt,lh))
        return measured

    def grid(self, y, rows, align, widths, pt, rh):
        c = self.c
        for delta, weight in [(0,1),(rh,.55),(len(rows)*rh,1)]:
            c.setLineWidth(weight)
            c.line(L,AH-y-delta,L+W,AH-y-delta)
        table = self.word.add_table(rows=len(rows),cols=len(widths))
        table.autofit = False
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        pr = table._tbl.tblPr
        mar = el("tblCellMar")
        for side in ("left","right","top","bottom"):
            mar.append(el(side, w="36" if side in ("left","right") else "0", type="dxa"))
        pr.append(mar)
        borders = el("tblBorders")
        for side in ("top","bottom"):
            borders.append(el(side,val="single",sz=8,color="111111"))
        pr.append(borders)
        for col,width in zip(table.columns,widths):
            col.width = Pt(width)
        for i, (row,values) in enumerate(zip(table.rows,rows)):
            row.height = Pt(rh)
            row.height_rule = WD_ROW_HEIGHT_RULE.EXACTLY
            x = L
            lat,cn = ("TR","Song") if i else ("TB","Hei")
            for j,(cell,value,width,a) in enumerate(zip(row.cells,values,widths,align,strict=True)):
                where = "left" if a=="l" else "center"
                self.put(x+(3 if a=="l" else width/2), y+(i+.5)*rh+pt*.34, value, pt,lat,cn,where)
                cell.width = Pt(width)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if i==0:
                    bd = el("tcBorders")
                    bd.append(el("bottom",val="single",sz=4,color="111111"))
                    cell._tc.get_or_add_tcPr().append(bd)
                p = cell.paragraphs[0]
                fmt(p,where,pt*1.25)
                wrun(p,value,pt-.1,lat,cn)
                x += width

    def emit_page(self, number, page):
        self.running(number)
        factor = 1.12
        while True:
            layout = self.measure(page,factor)
            free = END-TOP-sum(b[4]+b[5] for b in layout)
            if free >= 0 or factor < .88:
                break
            factor -= .01
        print(f"Page {number:2d}: spacing {factor:.2f}, free {free:.1f} pt")
        if free < 0:
            raise ValueError("页面超长")
        gap = min(6,free/max(1,sum(1 for b in layout if b[4] >= 3)))
        y = TOP
        for i,(kind,text,info,url,before,height,pt,lh) in enumerate(layout):
            margin = before+(gap if before >= 3 else 0)
            y += margin
            if kind == "table":
                self.grid(y,text,info,url,pt,lh)
            elif kind == "fig":
                self.c.saveState()
                self.c.translate(L, AH-y)
                self.c.scale(W/WIDTH,W/WIDTH)
                FIGURES[text][0](Drawing(self.c,0,0))
                self.c.restoreState()
                # 独立图上另有标题与注记，论文版在正文中排图题。
                with Image.open(self.home/"figures"/(text+".png")) as raw:
                    r = raw.width/(WIDTH+48)
                    image = raw.crop(tuple(round(v*r) for v in (24,45,WIDTH+24,45+FIGURES[text][1])))
                    stream = io.BytesIO()
                    image.save(stream,format="PNG")
                    stream.seek(0)
                p = self.word.add_paragraph()
                # 固定行距会使 WPS 裁掉行内图片上方的图例。由图片决定行高。
                fmt(p, "center", None, 6)
                picture = p.add_run()
                picture.font.size = Pt(1)
                picture.add_picture(stream, width=Pt(W-2))
            else:
                _,_,_,lat,cn,align = STYLES[kind]
                if kind in ("heading","section","title"):
                    dest = f"s{number}_{i}"
                    self.c.bookmarkPage(dest)
                    self.c.addOutlineEntry(text,dest,level=int(kind=="section"))
                for j,line in enumerate(info):
                    ind = 2*pt if j==0 and kind=="para" else 0
                    x = L+(W/2 if align=="center" else ind)
                    a = "left" if j==len(info)-1 and align=="justify" else align
                    self.put(x,y+(j+.5)*lh+.33*pt,line,pt,lat,cn,a,W-ind)
                style = {"heading":"Heading 1","section":"Heading 2","title":"Title"}.get(kind,"Normal")
                par = self.word.add_paragraph(style=style)
                fmt(par,align,lh*.98,margin*.76,2 if kind=="ecap" else 0,2*pt if kind=="para" else 0)
                if not i and number>1:
                    par.paragraph_format.page_break_before = True
                if url:
                    self.c.linkURL(url,(L,AH-y-height,L+length(text,pt,lat,cn),AH-y),thickness=0)
                    link = el("hyperlink")
                    link.set(qn("r:id"),par.part.relate_to(url,RT.HYPERLINK,is_external=True))
                    link.append(wrun(par,text,pt,lat,cn)._element)
                    par._p.append(link)
                else:
                    wrun(par,text,pt,lat,cn)
            y += height
        self.c.showPage()

    def save(self):
        if self.blocks:
            self.page()
        stem = "Proposal" if self.proposal else "Report"
        if self.proposal and len(self.pages) != 1:
            raise ValueError("提案须为一页")
        self.c = Canvas(str(self.home/(stem+".pdf")),pagesize=A4,invariant=1,pageCompression=1)
        self.c.setTitle(self.title)
        self.c.setAuthor(self.author)
        self.c.setCreator("算法分析与设计课程实验")
        self.word = Document()
        self.word.core_properties.author = self.author
        self.word.core_properties.title = self.title
        self.word.core_properties.comments = ""
        sec = self.word.sections[0]
        sec.page_width,sec.page_height = Pt(AW),Pt(AH)
        sec.left_margin,sec.right_margin = Pt(L),Pt(L)
        sec.top_margin,sec.bottom_margin = Pt(TOP),Pt(AH-END-13)
        sec.header_distance = Pt(33)
        for name in ("Title","Heading 1","Heading 2","Normal"):
            style = self.word.styles[name]
            style.font.name = "Times New Roman"
            fonts_node = style._element.rPr.rFonts
            for attr in list(fonts_node.attrib):
                if attr.lower().endswith("theme"):
                    del fonts_node.attrib[attr]
            pr = style._element.get_or_add_pPr()
            for v in list(pr):
                if v.tag in (qn("w:pBdr"),qn("w:spacing")):
                    pr.remove(v)
        sec.different_first_page_header_footer = True
        headers = [(sec.header, self.title, "odd"),
                   (sec.first_page_header, f"算法分析与设计   {self.label}                                      北京大学   2026 年 12 月", "first")]
        if not self.proposal:
            self.word.settings.odd_and_even_pages_header_footer = True
            headers.append((sec.even_page_header, self.author, "even"))
        for header, txt, side in headers:
            par = header.paragraphs[0]
            if side == "first":
                fmt(par,"center",16)
                wrun(par,txt,9)
            else:
                fmt(par,"left",16)
                par.style = "Normal"
                tabs = par.paragraph_format.tab_stops
                tabs.add_tab_stop(Pt(W/2), WD_TAB_ALIGNMENT.CENTER)
                tabs.add_tab_stop(Pt(W), WD_TAB_ALIGNMENT.RIGHT)
                if side == "odd":
                    wrun(par, "\t"+txt+"\t", 9)
                par._p.append(el("fldSimple",instr="PAGE"))
                if side == "even":
                    wrun(par, "\t"+txt, 9)
            bd = el("pBdr")
            bd.append(el("bottom",val="single",sz=5,space=4,color="222222"))
            par._p.get_or_add_pPr().append(bd)
        for number,page in enumerate(self.pages,1):
            self.emit_page(number,page)
        self.c.save()
        self.word.save(self.home/(stem+".docx"))
        # Proposal.md 是手工编辑的输入，不能像 Report.md 一样覆盖。
        if self.proposal:
            return
        (self.home/"Report.md").write_text("\n\n".join(self.md)+"\n", encoding="utf8")
