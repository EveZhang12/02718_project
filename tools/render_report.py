"""Render the Chinese report source as an editable DOCX and a font-embedded PDF."""
from pathlib import Path
from xml.sax.saxutils import escape
import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,PageBreak
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_CENTER

ROOT=Path(__file__).resolve().parents[1]


def render():
    content=json.loads((ROOT/'reports/report_content_zh.json').read_text(encoding='utf-8'))
    doc=Document()
    sec=doc.sections[0];sec.top_margin=Inches(.65);sec.bottom_margin=Inches(.65)
    sec.left_margin=Inches(.72);sec.right_margin=Inches(.72)
    style=doc.styles['Normal'];style.font.name='Microsoft YaHei';style.font.size=Pt(10)
    style._element.rPr.rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
    style.paragraph_format.space_after=Pt(7)
    pdfmetrics.registerFont(TTFont('ReportChinese','C:/Windows/Fonts/simhei.ttf'))
    styles=getSampleStyleSheet()
    for name in ['Normal','Title','Heading1','Heading2']:
        styles[name].fontName='ReportChinese';styles[name].wordWrap='CJK'
    styles['Normal'].fontSize=9.5;styles['Normal'].leading=15
    styles['Title'].fontSize=19;styles['Title'].leading=27
    styles['Heading1'].fontSize=13;styles['Heading1'].leading=20
    styles['Heading2'].fontSize=11;styles['Heading2'].leading=17
    styles['Heading1'].keepWithNext=True
    styles['Heading2'].keepWithNext=True
    styles.add(ParagraphStyle('SmallCJK',fontName='ReportChinese',fontSize=8,leading=12,wordWrap='CJK'))
    story=[];plain=[]
    for block in content:
        kind=block['type']
        if kind in ['title','heading','subheading','paragraph']:
            text=block['text'];plain.append(text+'\n')
            if kind=='title':doc.add_heading(text,0);ps='Title'
            elif kind=='heading':doc.add_heading(text,1);ps='Heading1'
            elif kind=='subheading':doc.add_heading(text,2);ps='Heading2'
            else:doc.add_paragraph(text);ps='Normal'
            story.append(Paragraph(escape(text),styles[ps]))
            if kind in ['paragraph','title']:
                story.append(Spacer(1,6))
        elif kind=='table':
            rows=block['rows'];plain.extend(' | '.join(map(str,r)) for r in rows);plain.append('\n')
            table=doc.add_table(rows=1, cols=len(rows[0]));table.style='Light Shading Accent 1'
            for cell,text in zip(table.rows[0].cells,rows[0]):cell.text=str(text)
            for row in rows[1:]:
                for cell,text in zip(table.add_row().cells,row):cell.text=str(text)
            values=[[Paragraph(escape(str(c)),styles['SmallCJK']) for c in r] for r in rows]
            widths=block.get('widths')
            if widths:widths=[w*468/sum(widths) for w in widths]
            pt=Table(values,colWidths=widths,repeatRows=1,hAlign='LEFT')
            pt.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#DCECF1')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#087E8B')),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#D5DDE1'))]))
            story.extend([pt,Spacer(1,10)])
        elif kind=='figure':
            path=ROOT/block['path'];doc.add_picture(str(path),width=Inches(6.7))
            doc.add_paragraph(block['caption'],style='Caption')
            from PIL import Image as PILImage
            with PILImage.open(path) as im:w,h=im.size
            width=468;height=width*h/w
            if height>430:width*=430/height;height=430
            story.extend([Image(str(path),width=width,height=height),Paragraph(escape(block['caption']),styles['SmallCJK']),Spacer(1,12)])
            plain.append(block['caption']+' ['+block['path']+']\n')
    doc.core_properties.title='GDSC2 to CTRPv2: Chinese project report'
    doc.core_properties.subject='Proposal-aligned project assembly and validated results'
    doc.save(ROOT/'reports/project_report_zh.docx')
    def footer(canvas,document):
        canvas.saveState();canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#607080'))
        canvas.drawString(42,24,'02-718 | GDSC2 -> CTRPv2 | 2026-11-28')
        canvas.drawRightString(553,24,str(document.page));canvas.restoreState()
    pdf=SimpleDocTemplate(str(ROOT/'reports/project_report_zh.pdf'),pagesize=(595.28,841.89),rightMargin=52,leftMargin=42,topMargin=40,bottomMargin=42,title='GDSC2 to CTRPv2 - Project Report',author='02-718 Project')
    pdf.build(story,onFirstPage=footer,onLaterPages=footer)
    (ROOT/'reports/project_report_zh.txt').write_text('\n'.join(plain)+'\n',encoding='utf-8')
    print('Rendered Chinese report as DOCX, PDF and TXT.')


if __name__=='__main__':render()
