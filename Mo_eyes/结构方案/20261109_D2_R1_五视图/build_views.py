"""以共享绘图坐标生成五向正投影；仅作方案表达，不生成制造CAD实体。"""
from pathlib import Path
import sys
import math
import json
import html
import hashlib

sys.path.insert(0, r'C:\Users\Amy\.codex\tmp\d2-drawing-libs')
from shapely.geometry import Polygon, box
from shapely.ops import unary_union, triangulate
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.units import mm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'图纸'; OUT.mkdir(exist_ok=True)
pdfmetrics.registerFont(TTFont('CN',r'C:\Windows\Fonts\simhei.ttf'))
W,H=420,297
INK,GRAY,BLUE,BROWN='#26303a','#6b7782','#176989','#8a5a31'
C=canvas.Canvas(str(OUT/'D2_R1_五视图与设计说明.pdf'),pagesize=(W*mm,H*mm))
C.setTitle('AI_Eyes D2 R1 五视图与设计说明')
SCENE=[]


class Part:
    """面片仅用于投影轮廓和遮挡，不承担实体有效性或体积计算。"""
    def __init__(self,name,faces,color,edge=INK):
        self.name=name;self.faces=faces;self.color=color;self.edge=edge
        self.points=[p for f in faces for p in f]
        SCENE.append(self)


def shell(name,front,back,color):
    faces=[front,list(reversed(back))]
    n=len(front)
    faces += [[front[i],front[(i+1)%n],back[(i+1)%n],back[i]] for i in range(n)]
    return Part(name,faces,color)


def front_y(x):
    # 仅在光机参考范围外回收前舱轮廓，避免把双目梁弯成镜框曲线。
    a=abs(x)
    return 12 if a<=38 else 12-(a-38)*10/44


outline=[(-82,6),(-78,10),(-61,11),(-40,12),(40,12),(64,12),
         (77,10),(82,6),(82,-5),(73,-8),(69,-8),(68,-16),(64,-20),
         (45,-20),(41,-17),(40,-11),(33,-10.5),(-35,-10.5),
         (-43,-9),(-58,-7),(-77,-7),(-82,-4)]
body=shell('自设计前舱',[(x,front_y(x),z) for x,z in outline],
           [(x,-10,z) for x,z in outline],'#e4e9ed')
# 前表面分段后再投影，避免将非共面边界当单个平面而出现假缺口。
body.faces=body.faces[1:]
profile=Polygon(outline)
for left,right in [(-82,-38),(-38,38),(38,82)]:
    region=profile.intersection(box(left,-30,right,20))
    for tri in triangulate(region):
        clipped=tri.intersection(region)
        parts=list(clipped.geoms) if hasattr(clipped,'geoms') else [clipped]
        for part in parts:
            if part.geom_type=='Polygon' and part.area>1e-9:
                body.faces.append([(x,front_y(x),z) for x,z in list(part.exterior.coords)[:-1]])
body.points=[v for f in body.faces for v in f]

# t为从前舱后壁向后的投影距离，尺寸是试排输入。
stations=[(0,77,10,16,-1),(20,77,10,16,-1.2),(40,77,9,14,-1.5),
          (70,77,7,12,-2),(100,75.5,5.5,10,-4),
          (118,73.5,5,9,-8),(132,71.5,5,8,-16),(145,70,5,8,-24)]


def state(t):
    for a,b in zip(stations,stations[1:]):
        if a[0]<=t<=b[0]:
            f=(t-a[0])/(b[0]-a[0]);return tuple(a[i]+f*(b[i]-a[i]) for i in range(1,5))
    return stations[-1][1:]


def arm(sign,name,rows,color,extra=.0):
    rings=[]
    for t,c,w,h,z in rows:
        rings.append([(sign*(c-w/2-extra),-10-t,z+h/2+extra),
                      (sign*(c+w/2+extra),-10-t,z+h/2+extra),
                      (sign*(c+w/2+extra),-10-t,z-h/2-extra),
                      (sign*(c-w/2-extra),-10-t,z-h/2-extra)])
    faces=[rings[0],rings[-1]]
    for a,b in zip(rings,rings[1:]):
        faces += [[a[i],a[(i+1)%4],b[(i+1)%4],b[i]] for i in range(4)]
    return Part(name,faces,color)


for sign,label in [(-1,'左'),(1,'右')]:
    arm(sign,label+'镜腿',stations,'#edf0f2')
    arm(sign,label+'耳段软套',stations[4:],'#b6c1c9',extra=.35)
    # 内侧维修盖，工作时不露出外置双线槽。
    face=[]
    for t,dz in [(10,4.6),(63,3.1),(63,-4.2),(10,-5.2)]:
        c,w,h,z=state(t);face.append((sign*(c-w/2-.15),-10-t,z+dz))
    Part(label+'内侧维修盖',[face],'#f8fafb',GRAY)


def disk(name,center,a,b,ra,rb,color,edge=INK,n=48):
    pts=[]
    for i in range(n):
        q=2*math.pi*i/n
        pts.append(tuple(center[k]+a[k]*ra*math.cos(q)+b[k]*rb*math.sin(q) for k in range(3)))
    return Part(name,[pts],color,edge)


for x,label in [(25,'深度接收窗1'),(-25,'深度接收窗2')]:
    disk(label,(x,front_y(x)+.4,0),(1,0,0),(0,0,1),3.6,3.6,'#8fa2af')
    disk(label+'光学区',(x,front_y(x)+.5,0),(1,0,0),(0,0,1),2.65,2.65,'#253c4d')
Part('投射窗',[[(2,12.5,-2),(6,12.5,-2),(6,12.5,2),(2,12.5,2)]],'#526879')
disk('原RGB窗口候选',(-45,front_y(-45)+.5,0),(1,0,0),(0,0,1),2,2,'#526879')
disk('SC0874窗口',(54,front_y(54)+.5,-3.6),(1,0,0),(0,0,1),3.475,3.475,'#253c4d')

# 后视维护盖是方案分件界面；未据此伪造螺钉孔位置。
Part('前舱后盖',[[(-39,-10.35,10),(38,-10.35,10),(38,-10.35,-8.5),(-39,-10.35,-8.5)]],'#f7f9fa',GRAY)
Part('RGB后盖',[[(41,-10.4,9),(67,-10.4,9),(67,-10.4,-16),(41,-10.4,-16)]],'#f7f9fa',GRAY)


def cylinder(name,p0,p1,r,color,n=12):
    v=[p1[i]-p0[i] for i in range(3)];norm=math.sqrt(sum(q*q for q in v));v=[q/norm for q in v]
    ref=[1,0,0] if abs(v[0])<.9 else [0,1,0]
    a=[v[1]*ref[2]-v[2]*ref[1],v[2]*ref[0]-v[0]*ref[2],v[0]*ref[1]-v[1]*ref[0]]
    an=math.sqrt(sum(q*q for q in a));a=[q/an for q in a]
    b=[v[1]*a[2]-v[2]*a[1],v[2]*a[0]-v[0]*a[2],v[0]*a[1]-v[1]*a[0]]
    rings=[]
    for p in [p0,p1]:
        rings.append([tuple(p[k]+r*(a[k]*math.cos(2*math.pi*j/n)+b[k]*math.sin(2*math.pi*j/n)) for k in range(3)) for j in range(n)])
    shell(name,rings[0],rings[1],color)


for x in [-9,9]:
    cylinder('鼻托支臂',(x,-9,-9),(x*1.15,-18,-22),1.0,'#a7b3bc')
    # 椭球只表达软垫外廓，不推导接触面积或压力。
    faces=[]
    for j in range(8):
        a=-math.pi/2+math.pi*j/8;b=-math.pi/2+math.pi*(j+1)/8
        for i in range(24):
            poly=[]
            for lat,lon in [(a,i),(a,i+1),(b,i+1),(b,i)]:
                q=2*math.pi*lon/24
                poly.append((x*1.15+3.1*math.cos(lat)*math.cos(q),-19+2.1*math.cos(lat)*math.sin(q),-24+6*math.sin(lat)))
            faces.append(poly)
    Part('鼻托软垫',faces,'#cbd7dd')

# 小键帽位于佩戴者左侧外面。右侧不复制假按钮来制造对称。
t=31;c,w,h,z=state(t)
disk('左主按键',(-c-w/2-.35,-10-t,z),(0,1,0),(0,0,1),4,2,'#acbcc6')
disk('触摸短纹',(-c-w/2-.42,-10-t,z+.2),(0,1,0),(0,0,1),1.2,.22,'#4b6172')

# 两侧独立候选引出，只表达机械路线，端子与线径尚未冻结。
for sign in [-1,1]:
    cylinder('耳后止拉套',(sign*70,-154,-24),(sign*70,-160,-32),2.0,'#8e9da8')
    cylinder('外线示意',(sign*70,-160,-32),(sign*69,-170,-49),1.15,'#7f909d')

VIEWS={
 '主视图':{'project':lambda p:(-p[0],-p[2]),'depth':lambda p:p[1],'axes':'从前向后看；图左为佩戴者右侧'},
 '俯视图':{'project':lambda p:(p[0],-p[1]),'depth':lambda p:p[2],'axes':'从上向下看；图上为前，图右为佩戴者右侧'},
 '左侧视图':{'project':lambda p:(-p[1],-p[2]),'depth':lambda p:-p[0],'axes':'佩戴者左侧；图左为前'},
 '右侧视图':{'project':lambda p:(p[1],-p[2]),'depth':lambda p:p[0],'axes':'佩戴者右侧；图右为前'},
 '后视图':{'project':lambda p:(p[0],-p[2]),'depth':lambda p:-p[1],'axes':'从后向前看；图左为佩戴者左侧'},
}


class Page:
    def __init__(self,name,num,subtitle=''):
        self.name=name;self.num=num
        self.svg=['<svg xmlns="http://www.w3.org/2000/svg" width="420mm" height="297mm" viewBox="0 0 420 297">','<rect width="420" height="297" fill="white"/>']
        self.rect(8,8,404,281,lw=.3)
        self.text(14,19,'AI_Eyes · D2 开放眉梁 / R1',5)
        self.text(14,28,name,4)
        self.text(405,19,'五视图设计稿 · 条件布局',3.2,BROWN,'end')
        self.text(405,28,subtitle or '同一绘图坐标投影；原厂外壳后续拆除',2.8,GRAY,'end')
        self.line(8,34,412,34,GRAY,.2)

    def text(self,x,y,t,size=3,color=INK,anchor='start'):
        C.setFont('CN',size*mm);C.setFillColor(color)
        {'start':C.drawString,'middle':C.drawCentredString,'end':C.drawRightString}[anchor](x*mm,(H-y)*mm,t)
        self.svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-family="Microsoft YaHei,SimHei,sans-serif" text-anchor="{anchor}">{html.escape(t)}</text>')

    def line(self,x,y,x2,y2,color=INK,lw=.22,dash=False):
        C.setStrokeColor(color);C.setLineWidth(lw*mm);C.setDash([2*mm,1.2*mm] if dash else [])
        C.line(x*mm,(H-y)*mm,x2*mm,(H-y2)*mm)
        d=' stroke-dasharray="2 1.2"' if dash else ''
        self.svg.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{lw}"{d}/>')

    def rect(self,x,y,w,h,color=GRAY,fill=None,lw=.2):
        self.poly([(x,y),(x+w,y),(x+w,y+h),(x,y+h)],fill,color,lw)

    def poly(self,pts,fill=None,color=INK,lw=.22):
        if not pts:return
        p=C.beginPath();p.moveTo(pts[0][0]*mm,(H-pts[0][1])*mm)
        for x,y in pts[1:]:p.lineTo(x*mm,(H-y)*mm)
        p.close();C.setStrokeColor(color);C.setLineWidth(lw*mm);C.setDash([])
        if fill:C.setFillColor(fill)
        C.drawPath(p,stroke=1,fill=int(bool(fill)))
        self.svg.append(f'<polygon points="{" ".join(f"{x},{y}" for x,y in pts)}" fill="{fill or "none"}" stroke="{color}" stroke-width="{lw}"/>')

    def leader(self,p0,p1,p2,label,color=GRAY):
        self.line(*p0,*p1,color,.2);self.line(*p1,*p2,color,.2)
        self.text(p2[0],p2[1]-2,label,2.9,color)

    def dim(self,a,b,y,label):
        self.line(a,y,b,y,BROWN,.2)
        for x,d in [(a,1),(b,-1)]:
            self.line(x,y,x+d*2,y-.8,BROWN,.2);self.line(x,y,x+d*2,y+.8,BROWN,.2)
        self.text((a+b)/2,y-2,label,2.7,BROWN,'middle')

    def notes(self,lines,y=226):
        self.line(14,y-7,406,y-7,GRAY,.18)
        for i,t in enumerate(lines):self.text(16,y+i*6,t,2.9,GRAY)

    def finish(self):
        self.line(8,261,412,261,GRAY,.2)
        self.text(14,269,'[D] 暂定绘图参数；[R] 原厂参考。TBD = 待测。单位：mm。',2.6,GRAY)
        self.text(14,278,'未完成实际装配、重量平衡或佩戴验证；本稿不能直接用于加工。',2.8,BROWN)
        self.text(14,285,'光孔、盖缝、软垫和出线形状为设计表达，内部器件与机构仍需核实。',2.5,GRAY)
        self.text(406,269,f'D2-R1-{self.num:03d} / 2026-11-09',2.8,INK,'end')
        self.text(406,280,f'{self.num} / 7',3,GRAY,'end')
        self.svg.append('</svg>')
        (OUT/f'{self.num:02d}_{self.name}.svg').write_text('\n'.join(self.svg),encoding='utf-8')
        C.showPage()


cache={}
for view,cfg in VIEWS.items():
    items=[]
    for obj in SCENE:
        polygons=[]
        for face in obj.faces:
            p=Polygon([cfg['project'](q) for q in face])
            if p.area>1e-8:
                if not p.is_valid:p=p.buffer(0)
                if not p.is_empty:polygons.append(p)
        if polygons:
            shape=unary_union(polygons)
            dep=sum(cfg['depth'](p) for p in obj.points)/len(obj.points)
            if obj.name in ['左耳段软套','右耳段软套']:
                parent=next(v for v in SCENE if v.name==obj.name[0]+'镜腿')
                dep=sum(cfg['depth'](p) for p in parent.points)/len(parent.points)+.02
            items.append((dep,obj,shape))
    cache[view]=sorted(items,key=lambda a:a[0])


def render(page,view,box):
    x,y,w,h=box;items=cache[view]
    bounds=unary_union([o[2] for o in items]).bounds
    u0,v0,u1,v1=bounds;k=min(w/(u1-u0),h/(v1-v0))
    cx=x+(w-k*(u1-u0))/2-k*u0;cy=y+(h-k*(v1-v0))/2-k*v0
    def map2(p):return cx+p[0]*k,cy+p[1]*k
    def map3(p):return map2(VIEWS[view]['project'](p))
    for dep,obj,geom in items:
        parts=list(geom.geoms) if hasattr(geom,'geoms') else [geom]
        for part in parts:
            if part.geom_type!='Polygon':continue
            page.poly([map2(q) for q in part.exterior.coords],obj.color,obj.edge,.24)
    return map3,k


# 第1页总览；所有视图调用同一场景，避免手工左右镜像时改错零件。
p=Page('五视图总览',1)
boxes=[('主视图',(14,43,128,100)),('后视图',(148,43,128,100)),
       ('左侧视图',(14,149,128,105)),('右侧视图',(148,149,128,105)),
       ('俯视图',(282,43,124,211))]
for view,(x,y,w,h) in boxes:
    p.rect(x,y,w,h);p.text(x+4,y+7,view,3.4)
    p.text(x+4,y+13,VIEWS[view]['axes'],2.15,GRAY)
    render(p,view,(x+8,y+22,w-16,h-31))
p.finish()

VIEW_NOTES={
 '主视图':['广角相机舱向中线收拢；保留整板空间，不以缩小镜头组件实现轻薄。',
          '中央保持双目50 [R]参考跨度；投射口与原RGB口分别保留，孔径和相对位置待实物核对。',
          '前框宽164 [D]仅用于本轮比例比较；按钮、软套和线端的完整外廓另核。'],
 '俯视图':['灰色区域显示前舱与镜腿外廓；中央光学区域保持直线刚性，外侧轮廓适当回收。',
          '内宽144 [D]、前舱深22 [D]仍是比较基准；原厂板件、接头、导热及线端未完成干涉检查。',
          '两侧独立耳后引线是候选路线，长线规格、夹持和牵拉待验证，不等同已实现双线集成。'],
 '左侧视图':['主按键位于固定前镜腿外侧，采用小键帽；具体开关、行程、回弹、防脱及按法未冻结。',
           '上缘外露双筋取消，导线位于内侧可拆盖后的空间；此图不把内部线材画成外部装饰。',
           '镜腿后段逐步收细，软套随耳段曲线变化；侧夹力与舒适性需要真实佩戴数据。'],
 '右侧视图':['右前局部舱容纳完整SC0874；右侧没有添加假按钮或无功能配重。',
           '摄像头窗口朝前，本侧视不额外画一个侧向摄像头；接口及走线空间须随实物核定。',
           '侧舱与后耳段形成连续支撑；固定和侧向力必须经框体传递，不由光机承受。'],
 '后视图':['图中可见前舱后盖、相机舱后盖和独立鼻托；镜腿维修盖位于内侧，正后方主要见其边缘。',
         '后盖提供装配维护入口；当前未冻结螺钉数量、孔位、绝缘导热及贴肤净空。',
         '后视不出现前向光学孔；鼻托/耳段和线束共同影响受力，尚未得出整副配平结论。'],
}

for num,view in enumerate(VIEWS,2):
    p=Page(view,num,VIEWS[view]['axes'])
    if view=='俯视图':
        m,k=render(p,view,(106,46,208,161))
        a=m((-82,12,0));b=m((82,12,0))
        p.dim(min(a[0],b[0]),max(a[0],b[0]),45,'前框宽 164 [D]')
        p.leader(m((0,12,4)),(324,61),(333,61),'中央光学内架区')
        p.leader(m((-77,-43,-1)),(60,100),(20,100),'按键在左侧外面')
        p.leader(m((77,-56,-1)),(328,117),(334,117),'内侧可开盖线槽')
        p.leader(m((70,-155,-24)),(326,193),(333,193),'独立耳后引出候选')
    else:
        m,k=render(p,view,(43,82,334,113))
        if view=='主视图':
            a=m((82,0,12));b=m((-82,0,12))
            p.dim(a[0],b[0],62,'前框宽 164 [D]')
            p.leader(m((54,front_y(54),-3.6)),(73,155),(18,155),'广角舱向中线收拢')
            p.leader(m((0,12,6)),(217,76),(247,76),'自设计眉梁外壳')
            p.leader(m((-10,-19,-24)),(247,177),(300,177),'独立软鼻托')
            p.text(42,207,'佩戴者右',3,BLUE);p.text(377,207,'佩戴者左',3,BLUE,'end')
        elif view=='后视图':
            p.leader(m((0,-10.35,4)),(207,70),(249,70),'可拆前舱后盖')
            p.leader(m((54,-10.4,-4)),(333,73),(344,73),'RGB后盖')
            p.leader(m((-10,-19,-24)),(160,183),(96,183),'鼻托支臂与软垫')
            p.text(42,207,'佩戴者左',3,BLUE);p.text(377,207,'佩戴者右',3,BLUE,'end')
        else:
            sign=-1 if view=='左侧视图' else 1
            p.text(28 if sign==-1 else 383,65,'前',3,BLUE)
            p.text(383 if sign==-1 else 28,65,'后',3,BLUE)
            if sign==-1:
                p.leader(m((-82,-41,-1.5)),(137,75),(162,75),'小型实体主按键')
            else:
                p.leader(m((54,front_y(54),-12)),(331,73),(262,73),'右前广角相机舱')
            p.leader(m((sign*74,-124,-10)),(112 if sign==1 else 302,170),
                     (31 if sign==1 else 311,170),'贴耳软套 / 待试戴')
            p.leader(m((sign*70,-161,-34)),(65 if sign==1 else 345,202),
                     (21 if sign==1 else 310,202),'止拉与线缆活动段')
    p.notes(VIEW_NOTES[view]);p.finish()

# 第7页记录取舍和质量缺项，避免五视图本身被当作配平证明。
p=Page('设计依据与重量边界',7,'本页是条件分析，非整机重量计算报告')
p.text(17,48,'本轮改变',4)
changes=['1. 保持D2开放眉梁与自设计外壳；后盖和鼻耳支撑作为独立维护/受力部分表达。',
         '2. SC0874中心由R0的右侧约66.7移动到本轮右侧54 [D]，减少单件横向力臂。',
         '3. 主键只设在佩戴者左侧；取消外露双线筋，画出内侧维修盖和两侧独立引线候选。',
         '4. 相机/处理板内部版次、真实叠层和线端仍待核；本轮没有把处理板移进活动镜腿。']
for i,t in enumerate(changes):p.text(17,59+i*7,t,3.1)
p.line(15,90,405,90,GRAY,.2)
p.text(17,102,'单件横向质量矩示例（只说明SC0874位置变化）',3.7)
p.text(17,113,'原厂约4 g参考 × 66.7 mm = 266.8 g·mm；本轮 × 54 mm = 216 g·mm。',3.2,BLUE)
p.text(17,123,'此单件参考质量矩减少约19%；不含舱壳、线端等，不能推成整副偏重减少19%。',3.1,BROWN)
p.line(15,133,405,133,GRAY,.2)
p.text(17,145,'完整质量/受力目前无法给出的原因',3.7)
rows=[('D435i拆壳内部件','实际版次、完整质量及质量中心尚未实测'),
      ('框壳、内架、热件与紧固','只绘制外形和分件界面；尚无实体体积、材料和真实固定'),
      ('音频、振动、按钮和线材','完整选件与连接配套未齐，不按零体积/零质量处理'),
      ('鼻托、耳部与衣领支撑','接触位置、刚度、牵拉和实际佩戴条件未测')]
for i,(a,b) in enumerate(rows):
    y=157+i*13;p.text(19,y,a,3.0);p.text(139,y,b,3.0,GRAY);p.line(17,y+4,403,y+4,GRAY,.12)
p.text(17,218,'完整总重、三维重心、鼻耳反力：TBD；不得以对称轮廓或另一侧按钮宣布配平。',3.2,BROWN)
p.text(17,230,'绘图参考：结构主方案第3、4、16、17节；SC0874约4 g为原厂参考，非本次称重。',2.9,GRAY)
p.text(17,241,'本稿输出PDF/SVG/PNG；未建立BRep装配实体，未导出STEP/STL，未执行拆机或实测。',2.9,GRAY)
p.finish();C.save()

parameters={
 'version':'D2-R1','status':'同一空间绘图坐标的五向投影，非制造CAD实体',
 'axes':{'X':'佩戴者右','Y':'前','Z':'上'},
 'draft_mm':{'front_width':164,'front_inner_width':144,'front_depth_center':22,
             'temple_rear_projection':145,'SC0874_center_x':54,'SC0874_center_z':-3.6},
 'reference_mm':{'stereo_baseline':50,'SC0874_board':[25,24,12.4]},
 'factory_reference_g':{'SC0874':4},
 'conditional_SC0874_lateral_mass_moment_gmm':{'R0':266.8,'R1':216},
 'assembly_mass_g':None,'assembly_center_of_mass':None,'support_reactions':None,
 'not_verified':['D435i内部版次和占位','全部器件/接头/线材','声音与振动完整布局','强度与散热','重量平衡','佩戴','制造'],
 'projection_check':{'shared_coordinate_scene':True,'view_count':5,
                     'solid_model':False,'mechanical_hidden_line_algorithm':False},
}
(ROOT/'绘图参数与边界.json').write_text(json.dumps(parameters,ensure_ascii=False,indent=2),encoding='utf-8')
checks={v:{'projected_components':len(cache[v]),'axis_note':VIEWS[v]['axes']} for v in VIEWS}
checks['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(ROOT/'绘图检查.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'pdf':str(OUT/'D2_R1_五视图与设计说明.pdf'),'pages':7,'views':list(VIEWS)},ensure_ascii=False))
