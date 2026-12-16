"""绘制供结构评审的二维方案；原厂参考、试排尺寸与待测项分别标注。"""
from pathlib import Path
import html
import json
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.units import mm

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '图纸'
OUT.mkdir(exist_ok=True)
pdfmetrics.registerFont(TTFont('CN', r'C:\Windows\Fonts\simhei.ttf'))
BLACK, GRAY, BLUE, PURPLE = '#17202a', '#65717c', '#146b91', '#895528'
LIGHT, PAPER = '#edf1f4', '#ffffff'
W, H = 420, 297
C = canvas.Canvas(str(OUT / 'D2_R0_结构方案图_三页.pdf'), pagesize=(W*mm, H*mm))
C.setTitle('AI_Eyes D2 R0 结构方案图 - 三视、内部布局、按键剖面')
C.setAuthor('AI_Eyes')


class Sheet:
    """PDF与SVG共享同一组二维图元，避免两份图纸相互漂移。"""
    def __init__(self, number, title):
        self.number = number
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="420mm" height="297mm" viewBox="0 0 420 297">', '<rect width="420" height="297" fill="white"/>']
        self.rect(8, 8, 404, 281, lw=.4)
        self.text(13, 18, 'AI_Eyes / D2 眉梁式开放镜架', 5)
        self.text(13, 27, title, 4)
        self.text(407, 18, 'R0 · 二维结构方案 / 待评审', 3.4, PURPLE, 'end')
        self.text(407, 27, '原厂外壳拆除后内置组件；未进入三维建模', 2.7, GRAY, 'end')
        self.line(8, 33, 412, 33, lw=.3)

    def line(self, x1, y1, x2, y2, color=BLACK, lw=.25, dash=False):
        C.setStrokeColor(color); C.setLineWidth(lw*mm)
        C.setDash([2*mm, 1.2*mm] if dash else [])
        C.line(x1*mm, (H-y1)*mm, x2*mm, (H-y2)*mm)
        da = ' stroke-dasharray="2 1.2"' if dash else ''
        self.svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{lw}"{da}/>')

    def rect(self, x, y, w, h, color=BLACK, fill=None, lw=.25, radius=0, dash=False):
        C.setStrokeColor(color); C.setLineWidth(lw*mm)
        C.setDash([2*mm, 1.2*mm] if dash else [])
        if fill: C.setFillColor(fill)
        if radius: C.roundRect(x*mm, (H-y-h)*mm, w*mm, h*mm, radius*mm, stroke=1, fill=int(bool(fill)))
        else: C.rect(x*mm, (H-y-h)*mm, w*mm, h*mm, stroke=1, fill=int(bool(fill)))
        da = ' stroke-dasharray="2 1.2"' if dash else ''
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" stroke="{color}" stroke-width="{lw}" fill="{fill or "none"}"{da}/>')

    def poly(self, points, color=BLACK, lw=.4, fill=None, close=False):
        p=C.beginPath(); p.moveTo(points[0][0]*mm,(H-points[0][1])*mm)
        for x,y in points[1:]: p.lineTo(x*mm,(H-y)*mm)
        if close:p.close()
        C.setStrokeColor(color);C.setLineWidth(lw*mm);C.setDash([])
        if fill:C.setFillColor(fill)
        C.drawPath(p,stroke=1,fill=int(bool(fill)))
        tag='polygon' if close else 'polyline'
        pts=' '.join(f'{x},{y}' for x,y in points)
        self.svg.append(f'<{tag} points="{pts}" stroke="{color}" stroke-width="{lw}" fill="{fill or "none"}"/>')

    def circle(self,x,y,r,color=BLACK,fill=None,lw=.25):
        C.setStrokeColor(color);C.setLineWidth(lw*mm);C.setDash([])
        if fill:C.setFillColor(fill)
        C.circle(x*mm,(H-y)*mm,r*mm,stroke=1,fill=int(bool(fill)))
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" stroke="{color}" stroke-width="{lw}" fill="{fill or "none"}"/>')

    def text(self,x,y,text,size=3,color=BLACK,anchor='start'):
        C.setFont('CN',size*mm);C.setFillColor(color)
        fn={'start':C.drawString,'middle':C.drawCentredString,'end':C.drawRightString}[anchor]
        fn(x*mm,(H-y)*mm,text)
        self.svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Microsoft YaHei,SimHei,sans-serif" font-size="{size}" text-anchor="{anchor}">{html.escape(text)}</text>')

    def lines(self,x,y,lines,size=2.9,step=5,color=BLACK):
        for i,t in enumerate(lines):self.text(x,y+i*step,t,size,color)

    def dim(self,x1,x2,y,label,color=PURPLE):
        self.line(x1,y,x2,y,color,.18)
        for x,s in [(x1,1),(x2,-1)]:
            self.poly([(x+s*1.8,y-.7),(x,y),(x+s*1.8,y+.7)],color,.18)
        self.text((x1+x2)/2,y-1.7,label,2.6,color,'middle')

    def vdim(self,x,y1,y2,label,color=PURPLE):
        self.line(x,y1,x,y2,color,.18)
        for y,s in [(y1,1),(y2,-1)]:self.poly([(x-.7,y+s*1.8),(x,y),(x+.7,y+s*1.8)],color,.18)
        self.text(x+2,(y1+y2)/2,label,2.6,color)

    def leader(self,points,label,color=GRAY,size=2.6):
        self.poly(points,color,.18)
        self.circle(*points[0],.65,color,color,.1)
        self.text(points[-1][0]+1,points[-1][1]-1,label,size,color)

    def panel(self,x,y,w,h,title):
        self.rect(x,y,w,h,GRAY,lw=.18)
        self.text(x+4,y+7,title,3.3)
        self.line(x,y+10,x+w,y+10,GRAY,.18)

    def finish(self,description):
        self.line(8,259,412,259,lw=.3)
        self.lines(13,266,['蓝色 = 原厂参考值 [R]；棕色 = 本轮试排值 [D]；TBD = 待测。',description],2.7,5)
        self.text(13,284,'未给加工公差；未检验装配、通光、热和佩戴。此版不得直接加工。',2.7,PURPLE)
        self.line(270,259,270,289,lw=.25)
        self.lines(275,266,[f'图号 D2-R0-00{self.number}     单位 mm',f'日期 2026-11-09     第 {self.number} / 3 页','比例按各视图标注；矢量图可放大'],2.8,7)
        self.svg.append('</svg>')
        (OUT/f'D2_R0_00{self.number}.svg').write_text('\n'.join(self.svg),encoding='utf-8')
        C.showPage()


# 第一页：使用统一试排参数画三视图，所有外形尺寸都保留假设身份。
s=Sheet(1,'01  总体三视与空间分配')
s.panel(12,39,234,213,'三视布局 / 外形试排，非人体实测')
s.panel(252,39,156,213,'尺寸依据与本轮改动')
ox,oy,k=29,76,1.1
outline=[(0,2),(4,0),(144,0),(160,3),(164,6),(164,18),(160,20),(108,20),(102,22),(60,22),(54,20),(31,20),(29,29),(25,31),(4,31),(0,27)]
s.poly([(ox+x*k,oy+y*k) for x,y in outline],fill='#f1f3f5',close=True)
s.text(29,58,'正视 / 1.1:1',2.8)
s.text(29,121,'图左 = 佩戴者右；图右 = 佩戴者左',2.5,GRAY)
for x in [57,107]:s.circle(ox+x*k,oy+10.5*k,3.7*k);s.circle(ox+x*k,oy+10.5*k,2.1*k)
s.rect(ox+75*k,oy+7.5*k,5*k,5*k,radius=.7)
s.circle(ox+121*k,oy+10.5*k,2*k,GRAY)
s.rect(ox+2.8*k,oy+3*k,25*k,24*k,BLUE,lw=.18,dash=True)
s.circle(ox+15.3*k,oy+12.6*k,3.475*k)
for x in [74,90]:
    s.line(ox+x*k,oy+22*k,ox+(x+(-2 if x==74 else 2))*k,oy+26*k,lw=.6)
    s.rect(ox+(x-3)*k,oy+26*k,5*k,9*k,radius=2)
s.line(ox+82*k,65,ox+82*k,115,GRAY,.15,True)
s.dim(ox,ox+164*k,68,'总宽 164 [D]')
for x in [57,107]:s.line(ox+x*k,oy+10.5*k,ox+x*k,oy+18*k,BLUE,.12)
s.dim(ox+57*k,ox+107*k,oy+18*k,'双目 50 [R]，待核实物',BLUE)
s.leader([(ox+122*k,oy+11*k),(223,96),(223,105)],'原RGB待核',GRAY,2.3)
s.text(29,132,'俯视 / 0.65:1',2.8)
tx,ty,kt=38,145,.65
s.rect(tx,ty,164*kt,22*kt,lw=.5,radius=2)
for side in [0,1]:
    x=tx+(0 if side==0 else 164)*kt
    sign=1 if side==0 else -1
    pts=[(x,ty+22*kt),(x,ty+80*kt),(x+sign*3*kt,ty+118*kt),(x+sign*6*kt,ty+145*kt),(x+sign*10*kt,ty+145*kt),(x+sign*8*kt,ty+113*kt),(x+sign*10*kt,ty+22*kt)]
    s.poly(pts,fill='#f1f3f5',close=True)
s.rect(tx+2.8*kt,ty+2*kt,25*kt,12.4*kt,BLUE,lw=.2,dash=True)
s.rect(tx+46.55*kt,ty+2*kt,70.9*kt,10.73*kt,BLUE,lw=.25,dash=True)
s.rect(tx+45.7*kt,ty+14*kt,72.6*kt,4.14*kt,BLUE,lw=.25,dash=True)
s.text(tx+82*kt,ty+34*kt,'前舱可拆后盖',2.4,GRAY,'middle')
s.dim(tx+10*kt,tx+154*kt,ty+66*kt,'佩戴内宽 144 [D]')
s.text(tx+82*kt,ty+84*kt,'按实际头宽重定',2.4,PURPLE,'middle')
s.text(157,132,'左侧视 / 0.48:1',2.8)
sx,sy,ks=157,155,.48
side=[(0,0),(22,0),(48,3),(95,6),(145,8),(160,14),(167,34),(160,37),(153,20),(140,18),(80,17),(35,18),(22,22),(0,22)]
s.poly([(sx+x*ks,sy+y*ks) for x,y in side],fill='#f1f3f5',close=True)
s.rect(sx+40*ks,sy+8*ks,8*ks,4*ks,PURPLE,radius=.7)
s.line(sx+24*ks,sy+5*ks,sx+145*ks,sy+10*ks,BLUE,.2,True)
s.poly([(sx+163*ks,sy+28*ks),(sx+169*ks,sy+44*ks),(sx+166*ks,sy+62*ks)],GRAY,.5)
s.dim(sx,sx+22*ks,sy-5,'前舱深 22 [D]')
s.dim(sx+22*ks,sx+167*ks,sy+29,'镜腿长 145 [D]')
s.lines(157,204,['01 按钮在固定前段外侧','02 导线收进内侧线槽','03 耳后保留柔性下行段','04 后段才收细，前舱不强行削薄'],2.6,6)
s.text(157,240,'外露双槽取消；接口尺寸尚待实测。',2.5,PURPLE)
s.lines(258,58,['[R] 有资料依据的参考包络','D430：70.9 × 14.2 × 10.73','D4 V3：72.6 × 16.2 × 4.14','SC0874：25 × 24 × 12.4','双目光心间距：50','D430/D4须与D435i内部实物逐项核对。'],2.9,6,BLUE)
s.line(258,95,402,95,GRAY,.15)
s.lines(258,104,['[D] 为讨论建立的外形试排','佩戴内宽 144；总宽 164；镜腿长 145。','中央眉梁高 22；局部相机舱高 31。','前舱深度 22；前镜腿截面约 10 × 16。','后耳段收窄；不增加无功能对称配重。','以上均不是实测尺寸或已批准外形。'],2.9,6,PURPLE)
s.line(258,142,402,142,GRAY,.15)
s.lines(258,151,['结构调整','前舱：刚性内架与外壳分工，光机不承受','镜腿夹持变形；后盖可拆，保留维修入口。','镜腿：只在按键及连接区域局部留厚度。','导线：走内部可开盖线槽，取消外露双筋。','按钮：小键帽 + 独立开关板 + 背部支撑，','详见第3页，不再画一块无机构的大胶垫。'],2.9,6)
s.line(258,195,402,195,GRAY,.15)
s.lines(258,204,['TBD / 暂不能冻结','佩戴者头宽、鼻梁/眼位、耳位；','拆壳后实际板卡与线端；原RGB的占位；','完整音频/振动、散热、线材弯曲与质量。','左侧按键为本轮建议，不代表已确认。'],2.9,6,GRAY)
s.finish('本页说明尺寸关系；参考件数据不等于这台实机的已核尺寸。')

# 第二页：将真实板件参考包络显式画出，并保留未知配件区。
s=Sheet(2,'02  前舱内部布局与装配关系')
s.panel(12,39,248,213,'前舱拆分 / 参考包络与装配顺序')
s.panel(266,39,142,213,'广角相机 / 光学与维护')
s.text(20,58,'光学总成正面参考 / 1.7:1',2.9)
x,y,q=38,70,1.7
s.rect(x,y,70.9*q,14.2*q,BLUE,lw=.35)
for cx in [10.45,60.45]:s.circle(x+cx*q,y+7.1*q,3*q,BLUE)
s.rect(x+29*q,y+4.3*q,5*q,5*q,BLUE,radius=.4)
s.dim(x,x+70.9*q,y-5,'70.9 [R]',BLUE)
s.text(38,102,'完整光机内架；双目基线保持，不按外形重排镜头。',2.7)
s.rect(180,70,63,26,GRAY,lw=.2,dash=True)
s.lines(184,78,['原RGB及原有连接','实物占位 TBD','未授权省略'],2.6,6,GRAY)
s.text(20,113,'处理板包络 / 1.7:1；示意拆分排列，不是线缆装配位置',2.7)
s.rect(36.6,121,72.6*q,16.2*q,BLUE,lw=.35)
s.text(98,134,'D4 V3 参考板件',3.1,BLUE,'middle')
s.text(98,143,'实际版次、接头及IMU位置待核',2.6,GRAY,'middle')
s.rect(180,121,63,27,GRAY,lw=.2,dash=True)
s.lines(184,129,['USB/内部互连接头区','占位与拔插方向 TBD','不把板外框当插头边界'],2.5,6,GRAY)
s.text(20,162,'A-A 前舱堆叠候选 / 2.5:1；向后依次装配',2.9)
x,y,q=30,177,2.5
s.poly([(x,y),(x+22*q,y),(x+22*q,y+22*q),(x,y+22*q)],lw=.5)
s.rect(x,y,1.6*q,5*q,BLACK,LIGHT)
s.rect(x,y+17*q,1.6*q,5*q,BLACK,LIGHT)
s.rect(x+(1.6+.5)*q,y+3.9*q,10.73*q,14.2*q,BLUE,'#edf7fb')
s.rect(x+(1.6+.5+10.73+1)*q,y+2.9*q,4.14*q,16.2*q,BLUE,'#edf7fb')
s.rect(x+(1.6+.5+10.73+1+4.14)*q,y+2.9*q,.8*q,16.2*q,PURPLE,'#f8eee1')
s.rect(x+20.4*q,y,1.6*q,22*q,BLACK,LIGHT)
s.line(x-5,y+11*q,x+22*q+5,y+11*q,GRAY,.15,True)
s.text(x-3,y+10*q,'光孔',2.2,GRAY,'end')
s.text(x-3,y+13*q,'TBD',2.2,GRAY,'end')
s.dim(x,x+22*q,y+22*q+7,'外深 22 [D]')
s.lines(102,181,['堆叠尺寸链 [D + R]','前壁 1.6 + 光学前隙 0.5','+ 光机参考 10.73 + 板间隙 1.0','+ D4参考 4.14 + 绝缘导热层 0.8','+ 后壁 1.6 = 20.37','22 - 20.37 = 1.63 余量'],2.8,6)
s.lines(102,224,['这1.63不保证接头、焊点与固定件容得下。','若实物/热/线端超出，增厚或重排，不能缩器件。'],2.5,5,PURPLE)
s.text(20,248,'前壁光孔须按真实入瞳、壳距和机械光锥确定，未在此冻结孔径。',2.6,GRAY)
s.text(274,58,'SC0874原板参考 / 2:1',2.9)
x,y,q=287,73,2
s.rect(x,y,25*q,23.862*q,BLUE,lw=.4)
for u,v in [(2,2),(23,2),(2,14.5),(23,14.5)]:s.circle(x+u*q,y+(23.862-v)*q,1.1*q,BLUE)
s.circle(x+12.5*q,y+(23.862-14.4)*q,3.475*q,BLUE)
s.line(x+12.5*q,y-2,x+12.5*q,y+50,GRAY,.15,True)
s.dim(x,x+25*q,y-6,'25 [R]',BLUE)
s.vdim(x+25*q+5,y,y+23.862*q,'23.862 [R]',BLUE)
s.text(277,133,'四孔直径2.2；孔距21 × 12.5 [R]',2.7,BLUE)
s.text(277,140,'完整厚度按12.4参考；AF活动空间另计。',2.7,BLUE)
s.lines(274,154,['固定方式','用板孔和支撑柱承载，避开镜筒/AF机构。','排线端保留翻锁、直段与弯折工作区。','SC0874放右前角局部舱，避免把整条','眉梁都增厚；舱底与眼位净空仍需核对。'],2.8,6)
s.lines(274,190,['前舱装配顺序','1. 内架固定完整光机与核实后的处理板。','2. 装绝缘、导热件及原有内部连接。','3. 接USB/RGB链，保留可拆止拉位置。','4. 合上后盖；检查通光和身体净空。','5. 后续实机校核标定、温升与佩戴。'],2.8,6)
s.text(274,239,'板卡不得跨活动关节任意移动。',2.7,PURPLE)
s.finish('包络来源：项目归档D400手册及SC0874官方机械图；图示布局为待验证候选。')

# 第三页：按键的力路径、限位与导线通道都画出来。
s=Sheet(3,'03  主按键机构、隐藏走线与待测输入')
s.panel(12,39,248,213,'左镜腿主按键 / 外侧面与 B-B 原理剖面')
s.panel(266,39,142,213,'线束布置与冻结前输入')
s.text(20,58,'外侧局部 / 4:1；尺寸均为机构试排 [D]',2.9)
s.rect(25,69,120,64,BLACK,LIGHT,.4,radius=3)
s.rect(66,91,34.4,18.4,PURPLE,lw=.2,radius=3)
s.rect(67.2,92.2,32,16,PURPLE,'#f5e9d8',.35,radius=3)
s.line(76,98,90,98,PURPLE,.6)
s.line(83.2,78,83.2,123,GRAY,.2,True)
s.text(83.2,76,'B',2.8,GRAY,'middle');s.text(83.2,129,'B',2.8,GRAY,'middle')
s.dim(67.2,99.2,117,'键帽长 8 [D]')
s.vdim(109,92.2,108.2,'4 [D]')
s.lines(155,76,['键帽：8 × 4；低凸约0.4。','开口：8.6 × 4.6试排。','每侧0.3装配间隙仅供试样。','实际间隙须随打印工艺修订。','','取消大凸点，改浅触摸短纹。','按键功能与按法另行确定。'],2.7,6,PURPLE)
s.text(20,150,'B-B 原理剖面 / 4.5:1；图左为镜腿外侧，图右为内侧',2.8)
x,y,q=30,165,4.5
# 外壳窗口、键帽与推杆，推力经开关、PCB支撑传回镜腿壳体。
s.rect(x,y,10*q,16*q,BLACK,fill=None,lw=.4)
s.rect(x,y,1.6*q,5.7*q,BLACK,LIGHT)
s.rect(x,y+10.3*q,1.6*q,5.7*q,BLACK,LIGHT)
s.rect(x+8.4*q,y,1.6*q,16*q,BLACK,LIGHT)
s.rect(x-.4*q,y+6*q,1.2*q,4*q,PURPLE,'#f5e9d8',radius=.8)
s.rect(x+.8*q,y+6.6*q,1.5*q,2.8*q,PURPLE,'#f5e9d8')
s.rect(x+1.6*q,y+5.4*q,.5*q,5.2*q,PURPLE,'#f5e9d8')
s.rect(x+2.3*q,y+7.2*q,.2*q,1.6*q,PURPLE,'#f5e9d8')
s.rect(x+2.5*q,y+5*q,4.3*q,6*q,GRAY,'#e4e9ed')
s.rect(x+6.8*q,y+3*q,.8*q,10*q,BLUE,'#c5e3ee')
s.rect(x+7.6*q,y+3*q,.8*q,3*q,BLACK,LIGHT)
s.rect(x+7.6*q,y+10*q,.8*q,3*q,BLACK,LIGHT)
s.poly([(x-7,y+8*q),(x-1,y+8*q)],PURPLE,.55)
s.poly([(x-2.7,y+8*q-1),(x-1,y+8*q),(x-2.7,y+8*q+1)],PURPLE,.4)
s.text(19,204,'按压',2.6,PURPLE)
s.leader([(x+.2*q,y+7*q),(91,174)],'键帽 + 推杆；内侧肩部防脱',GRAY,2.5)
s.leader([(x+4.5*q,y+8*q),(91,188)],'开关示意：6 × 6 × 4.3，型号待测',GRAY,2.5)
s.leader([(x+7.2*q,y+11*q),(91,204)],'小板固定在壳体支撑上，不能悬空',GRAY,2.5)
s.lines(94,220,['行程S按实际开关确定；压到底前有壳体止挡。','静置不预压开关；复位方式随实选件确定。','不能把侧按压力传给前端光机。'],2.7,6)
s.text(20,248,'剖面为机构原理；防脱肩、止挡、螺钉/卡扣尚需细化，不是加工剖面。',2.5,PURPLE)
s.text(274,58,'固定镜腿内部路线 / 示意',2.9)
s.rect(275,69,120,26,BLACK,LIGHT,.35,radius=3)
s.line(278,75,387,75,BLUE,.4,True)
s.line(278,78,387,78,BLUE,.4,True)
s.rect(297,84,14,6,PURPLE,lw=.3,radius=1.5)
s.poly([(387,75),(394,84),(399,103),(397,112)],BLUE,.45)
s.lines(274,121,['线槽在壳内，内侧可拆盖用于装线维修。','导线绕开按键背部、螺柱和光学固定面。','出口止拉夹独立于连接器；留转头活动量。','USB与RGB链保持独立，是否成束及槽宽','取决于真实接口、线径和最小弯曲半径。','当前没有把CSI长线或转换板当作已解决。'],2.7,6)
s.line(273,157,400,157,GRAY,.2)
s.lines(274,168,['进入尺寸冻结前，集中补齐四组输入','A. 舒适眼镜的内宽、镜腿长度、鼻托位置。','B. D435i拆壳后各面、板件与接头尺寸。','C. 现有轻触开关及线材：尺寸、行程、','   按压方向、插头与自然弯曲空间。','D. 音频/振动、散热件的实际安装体积。'],2.8,6)
s.lines(274,213,['资料不足时只保留本版“试排”，','不把原厂壳尺寸套给裸件，也不靠效果图','承诺最终厚度、重量或制造可行性。'],2.8,6,PURPLE)
s.finish('本轮建议：取消外露双线槽与大胶垫；将按钮、导线、支撑及限位共同设计。')
C.save()
inputs={
    'status':'二维结构试排，非加工图，未进入三维建模',
    'factory_reference_mm':{'D430_max':[70.9,14.2,10.73],'D4_V3_max':[72.6,16.2,4.14],'SC0874_envelope':[25,24,12.4],'stereo_baseline':50},
    'unverified_design_mm':{'inner_width':144,'overall_width':164,'temple_length':145,'front_depth':22,'brow_height':22,'button_cap':[8,4],'button_local_section':[10,16]},
    'stack_trial_mm':[1.6,.5,10.73,1.0,4.14,.8,1.6],
    'needs_measured':['head_geometry','actual_D435i_internals_and_revisions','internal_connectors','switch','head_to_box_cables','audio_haptics_thermal'],
    'warning':'原厂参考数据尚未与这台实购D435i内部件逐项核对；几何无碰撞与制造通过均未验证'
}
(ROOT/'尺寸输入与状态.json').write_text(json.dumps(inputs,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'pdf':str(OUT/'D2_R0_结构方案图_三页.pdf'),'pages':3,'stack_sum':round(sum(inputs['stack_trial_mm']),2)},ensure_ascii=False))
