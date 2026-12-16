"""从同一组参数生成占位俯视、剖面与CAD爆炸示意。"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from build_cager import A, P, dims, route, box

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"views"; OUT.mkdir(exist_ok=True)
D = dims(); R = route(D)
FONT = Path("C:/Windows/Fonts/msyh.ttc")


def font(size):
    return ImageFont.truetype(str(FONT),size)


def start(title, sub):
    im=Image.new("RGB",(1500,1050),"#f4f7f9")
    dr=ImageDraw.Draw(im)
    dr.text((50,28),title,font=font(36),fill="#16374b")
    dr.text((50,82),sub,font=font(19),fill="#526b79")
    return im,dr


def label(dr,xy,s,size=19,color="#16374b"):
    dr.text(xy,s,font=font(size),fill=color)


def plan():
    im,dr=start("Cager + NX 腰盒｜X-Z立面布局", "贴身背板在Y=0；电池长边沿Z竖放，载板竖放、风扇朝Y+。全部尺寸为工作占位。")
    s=2.45;x0=75;z0=825
    q=lambda x,z:(x0+x*s,z0-z*s)
    def rect(x,z,dx,dz,fill,outline="#29495b"):
        dr.rectangle((*q(x,z+dz),*q(x+dx,z)),fill=fill,outline=outline,width=3)
    rect(0,0,D["W"],D["D"],"#d5e1e8")
    rect(D["e1"],D["D"]-D["corridor_y0"],A["separator"],D["corridor_y0"],"#697e89")
    bo=D["board_origin"];rect(bo[0],D["D"]-(bo[1]+79),100,79,"#6db0a0")
    p=D["battery_origin"];sx,sy,_=D["battery_xyz"]
    rect(p[0],D["D"]-(p[1]+sy),sx,sy,"#f4d16f","#815e16")
    dr.line([q(x,z) for x,_,z in R["assumed_waypoints_XYZ"]],fill="#c44431",width=7,joint="curve")
    label(dr,(730,175),"同盒旁置：左NX/C1201，右Cager",26)
    label(dr,(730,230),"工作假设：Cager 100×200×50 mm；真实三维未知")
    label(dr,(730,300),"电源连接：C1 USB-C输出口 → C-C线 → 固定15V母转DC头 → 载板")
    label(dr,(730,355),f"C-C端到端路线+维修余量约 {R['estimated_required_mm']} mm")
    label(dr,(730,405),f"200mm：{'可容纳' if R['candidate_fit_by_mm']['200'] else '超长失败'}；300mm：{'长度初筛可容纳' if R['candidate_fit_by_mm']['300'] else '超长失败'}；弯曲半径待测")
    label(dr,(730,475),"红线下缘绕开隔板；角点只示意，不代表可弯折")
    label(dr,(730,530),"电池向+X抽出；先断内部线，抽出空间需实配")
    label(dr,(730,585),"头腰线束从左侧过线口/止拉环外出")
    label(dr,(730,640),"服务开口在下缘；实际接口中心未知，未开定板孔")
    label(dr,(75,945),f"假设外包络 X宽{D['W']:.1f} × Y向外{D['H']:.1f} × Z高{D['D']:.1f} mm；不含真实腰带及插头突出",19)
    im.save(OUT/"01_layout.png")


def section():
    im,dr=start("Cager + NX 腰盒｜Y-Z侧剖面", "Y=0贴身封闭背板，Y+向外；结构壳、板卡和电池包络的竖向关系。")
    s=2.45;z0=825
    def rect(x0,y,z,dy,dz,fill):
        dr.rectangle((x0+y*s,z0-(z+dz)*s,x0+(y+dy)*s,z0-z*s),fill=fill,outline="#29495b",width=3)
    for x0 in (115,390):
        rect(x0,0,0,D["H"],A["wall"],"#8198a4")
        rect(x0,0,D["D"]-A["wall"],D["H"],A["wall"],"#8198a4")
        rect(x0,0,0,A["floor"],D["D"],"#8198a4")
        rect(x0,D["H"]-A["lid"],0,A["lid"],D["D"],"#8198a4")
    bo=D["board_origin"]
    rect(115,bo[2],D["D"]-(bo[1]+79),A["carrier_pcb_thickness"],79,"#6db0a0")
    rect(115,bo[2]+A["carrier_pcb_thickness"],D["D"]-(bo[1]+79),A["carrier_top_stack"],79,"#a2cbbf")
    p=D["battery_origin"]
    rect(390,p[2],D["D"]-(p[1]+D["battery_xyz"][1]),D["battery_xyz"][2],D["battery_xyz"][1],"#f4d16f")
    label(dr,(115,840),"电子仓 Y-Z",18)
    label(dr,(390,840),"Cager仓 Y-Z",18)
    label(dr,(690,185),"Y=0贴身背板；背后还有8mm穿带支架",22)
    label(dr,(690,245),"Y+外侧：风扇朝外，侧槽为风道候选",22)
    label(dr,(690,320),"C1201顶35、底8、PCB1.6mm仍是假设",22)
    label(dr,(690,385),"电池厚50mm仍是假设；壳体向外约67mm",22)
    label(dr,(690,455),"可拆盖、六孔柱与底部SSD包络见STEP",22)
    label(dr,(690,525),"C-C线、取电头、DC口工作位置可改参数",22)
    label(dr,(690,595),"温度、真实风向、贴身感受待现场量测",22)
    label(dr,(80,945),"两仓分别剖开，共用Y/Z比例；接头及线束碰撞请看完整CAD矩阵。",19)
    im.save(OUT/"02_section.png")


def exploded():
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    from build_cager import build
    _,_,parts=build()
    im,dr=start("Cager + NX 腰盒｜CAD爆炸占位", "结构件与器件包络同源；黄色仅表示假设，不代表电池或接头外形已测。")
    ren=vtk.vtkRenderer();ren.SetBackground(244/255,247/255,249/255)
    items=[("底壳",parts["base"],(0,0,0),(0.5,0.62,0.7)),
           ("托盘",parts["battery_tray"],(70,0,-10),(0.52,0.66,0.75)),
           ("Cager未知包络",parts["Cager_UNKNOWN_xyz_placeholder"],(75,15,10),(0.94,0.73,0.30)),
           ("C1201",parts["C1201_PCB_placeholder"],(-25,45,0),(0.35,0.70,0.58)),
           ("上盖",parts["removable_lid"],(340,0,0),(0.58,0.69,0.76))]
    for _,shape,offset,color in items:
        verts,faces=shape.tessellate(.5,.5)
        pts=vtk.vtkPoints()
        for v in verts:pts.InsertNextPoint(v.x+offset[0],v.y+offset[1],v.z+offset[2])
        cells=vtk.vtkCellArray()
        for f in faces:
            cells.InsertNextCell(3)
            for idx in f:cells.InsertCellPoint(idx)
        poly=vtk.vtkPolyData();poly.SetPoints(pts);poly.SetPolys(cells)
        mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(poly)
        actor=vtk.vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetColor(*color);ren.AddActor(actor)
    cam=ren.GetActiveCamera();cam.SetPosition(550,550,420);cam.SetFocalPoint(125,120,85);cam.SetViewUp(0,0,1)
    cam.ParallelProjectionOn();ren.ResetCamera()
    win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetSize(1300,690);win.AddRenderer(ren);win.Render()
    grab=vtk.vtkWindowToImageFilter();grab.SetInput(win);grab.Update()
    arr=vtk_to_numpy(grab.GetOutput().GetPointData().GetScalars()).reshape(690,1300,-1)
    im.paste(Image.fromarray(np.flipud(arr)),(80,145));win.Finalize()
    label(dr,(80,870),"装拆候选：关机断电 → 拆盖 → 拔内部供电线 → 沿+X抽出电池托盘",22)
    label(dr,(80,920),"电池真实三维、质量、固定带、扣位和插头维修空间均未通过实配",21)
    im.save(OUT/"03_exploded.png")


if __name__=="__main__":
    plan();section();exploded()
