"""同一参数与CAD生成标注图；PNG与SVG使用相同的绘图坐标与颜色。"""

import html
import json
import math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from build_compute_box import build,P

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"views";OUT.mkdir(exist_ok=True)
FONT=Path("C:/Windows/Fonts/msyh.ttc")
INK="#153243";GRAY="#dce5ea";YELLOW="#ffd05a";GREEN="#237e66";BLUE="#377eaa"


class Canvas:
    def __init__(self,title,sub):
        self.im=Image.new("RGB",(1600,1060),"#f5f7f8")
        self.draw=ImageDraw.Draw(self.im)
        self.svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1060" viewBox="0 0 1600 1060">',
                  '<rect width="1600" height="1060" fill="#f5f7f8"/>']
        self.text(50,32,title,36)
        self.text(50,88,sub,19,"#4a6270")

    def text(self,x,y,s,size=20,color=INK):
        self.draw.text((x,y),s,font=ImageFont.truetype(str(FONT),size),fill=color)
        self.svg.append(f'<text x="{x}" y="{y+size}" font-family="Microsoft YaHei,sans-serif" font-size="{size}" fill="{color}">{html.escape(s)}</text>')

    def rect(self,x,y,w,h,fill=GRAY,stroke=INK,sw=2):
        self.draw.rectangle((x,y,x+w,y+h),fill=fill,outline=stroke,width=sw)
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def line(self,points,color=INK,width=2):
        self.draw.line(points,fill=color,width=width)
        self.svg.append(f'<polyline points="'+" ".join(f"{x},{y}" for x,y in points)+f'" fill="none" stroke="{color}" stroke-width="{width}"/>')

    def poly(self,points,fill,outline=None):
        self.draw.polygon(points,fill=fill,outline=outline)
        self.svg.append('<polygon points="'+" ".join(f"{x:.2f},{y:.2f}" for x,y in points)+f'" fill="{fill}"'+(f' stroke="{outline}"' if outline else '')+'/>' )

    def circle(self,x,y,r,fill=INK):
        self.draw.ellipse((x-r,y-r,x+r,y+r),fill=fill)
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}"/>')

    def arrow(self,p,q,color=BLUE):
        self.line([p,q],color,4)
        vec=np.array(p)-np.array(q);vec=vec/np.linalg.norm(vec)
        ort=np.array([-vec[1],vec[0]])
        self.poly([q,tuple(np.array(q)+vec*15+ort*7),tuple(np.array(q)+vec*15-ort*7)],color)

    def save(self,name):
        self.text(50,1014,"黄色 = ASSUMPTION / 未选实物；蓝灰 = 自设计配合样件；绿色 = 已核平面/孔位。非生产文件，非热/佩戴验收。",18,"#61552b")
        self.im.save(OUT/(name+".png"))
        (OUT/(name+".svg")).write_text("\n".join(self.svg+["</svg>"]),encoding="utf-8")


def exploded(d,parts):
    # 使用深度缓冲，避免按三角形中心排序产生穿透假象。
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    c=Canvas("计算盒｜同源CAD爆炸视图","蓝灰为结构件；黄色为器件或电源预留包络。布局研究，未制造放行。")
    renderer=vtk.vtkRenderer();renderer.SetBackground(245/255,247/255,248/255)
    for p in parts:
        vectors,faces=p["shape"].tessellate(.18,.2)
        points=vtk.vtkPoints()
        offset=np.array(p["explosion"])
        for v in vectors:points.InsertNextPoint(*(np.array(v.toTuple())+offset))
        cells=vtk.vtkCellArray()
        for face in faces:
            cells.InsertNextCell(3)
            for i in face:cells.InsertCellPoint(i)
        poly=vtk.vtkPolyData();poly.SetPoints(points);poly.SetPolys(cells)
        mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(poly)
        actor=vtk.vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetColor(*p["color"])
        renderer.AddActor(actor)
    camera=renderer.GetActiveCamera();camera.SetPosition(420,440,380);camera.SetFocalPoint(125,55,55);camera.SetViewUp(0,0,1)
    camera.ParallelProjectionOn();renderer.ResetCamera()
    window=vtk.vtkRenderWindow();window.SetOffScreenRendering(1);window.SetSize(1450,720);window.AddRenderer(renderer);window.Render()
    grab=vtk.vtkWindowToImageFilter();grab.SetInput(window);grab.Update()
    raw=grab.GetOutput();arr=vtk_to_numpy(raw.GetPointData().GetScalars()).reshape(720,1450,-1)
    c.im.paste(Image.fromarray(np.flipud(arr)),(75,145));window.Finalize()
    c.text(65,895,"拆卸：正常关机断电 → 拆顶盖 → 拔电池内部接头 → 卸侧锁条 → 向侧面抽出托盘。",22)
    c.text(65,940,"电池固定压带、线端、紧固件和导风罩仍待实配；黄色块不表示器件的准确外观。",22)
    c.text(50,1014,"参数与STEP为几何依据；图片只供查看布局，不代替实物装配、电源、散热和佩戴验证。",19)
    c.im.save(OUT/"03_exploded.png")
