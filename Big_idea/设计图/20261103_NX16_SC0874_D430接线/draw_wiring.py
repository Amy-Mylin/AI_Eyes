"""绘制可复核的端口级接线图；虚线明确保留尚未验证的组合。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib import font_manager


OUT = Path(__file__).resolve().parent
FONT = font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["font.family"] = "Microsoft YaHei"
COLORS = {
    "ink": "#182c3c", "muted": "#526875", "border": "#b8c8ce",
    "usb": "#1767a6", "rgb": "#a56512", "control": "#27684d",
    "audio": "#73558d", "power": "#ab4242", "paper": "#ffffff",
}


def label(ax, x, y, text, size=12, ha="left", va="center", color="ink", weight="normal"):
    return ax.text(x, y, text, fontsize=size, ha=ha, va=va,
                   color=COLORS.get(color, color), fontproperties=FONT,
                   weight=weight, zorder=8)


def box(ax, x, y, w, h, title, detail="", color="usb", pending=False, size=12):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.025,rounding_size=0.09",
                          linewidth=1.3, edgecolor=COLORS[color],
                          facecolor="#f6f9fa", linestyle="--" if pending else "-", zorder=4)
    ax.add_patch(patch)
    label(ax, x + w / 2, y + h * (.67 if detail else .5), title,
          size, ha="center", weight="bold")
    if detail:
        label(ax, x + w / 2, y + h * .27, detail, size - 1,
              ha="center", color="muted")
    return patch


def wire(ax, start, end, color="usb", pending=False, text="", offset=(0, .2), bidir=False):
    arrow = FancyArrowPatch(start, end, arrowstyle="<->" if bidir else "->",
                            mutation_scale=14, linewidth=1.8,
                            color=COLORS[color], linestyle="--" if pending else "-", zorder=5)
    ax.add_patch(arrow)
    if text:
        label(ax, (start[0] + end[0]) / 2 + offset[0],
              (start[1] + end[1]) / 2 + offset[1], text,
              10, ha="center", color=color)


def setup(title, subtitle, size=(18, 11)):
    fig, ax = plt.subplots(figsize=size)
    fig.patch.set_facecolor(COLORS["paper"])
    ax.set(xlim=(0, 18), ylim=(0, 11))
    ax.axis("off")
    fig.subplots_adjust(left=.025, right=.975, top=.98, bottom=.02)
    label(ax, .3, 10.53, title, 21, weight="bold")
    label(ax, .3, 10.02, subtitle, 11, color="muted")
    return fig, ax


def save(fig, name):
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=180, facecolor=COLORS["paper"])
    plt.close(fig)


def overview():
    fig, ax = setup("02｜整机连接：NX 16GB + SC0874 + D430/D4 V3",
                    "参考：带相机口和 USB 主机口的微雪 NX 套件；不是所有 NX 载板通用。实线＝接口有资料依据；虚线＝该组合待验证。")
    for left, right, name in [(.3, 5.8, "眼镜：光学与必要前端"), (6.1, 10.2, "随身线束：多路分别连接"), (10.5, 17.7, "计算盒：主控、控制器与电池")]:
        ax.axvspan(left, right, ymin=.20, ymax=.85, color="#f1f5f6", zorder=0)
        label(ax, left + .15, 9.05, name, 14, weight="bold")

    box(ax, .65, 7.65, 1.85, .9, "D430", "完整光机 / 50 pin")
    box(ax, 3.7, 7.65, 1.75, .9, "D4 V3", "USB-C 接口")
    wire(ax, (2.53, 8.1), (3.66, 8.1), text="D1 柔性互连", offset=(0, .31))
    wire(ax, (5.5, 8.1), (10.82, 8.1), text="D2  USB 3：A 转 C，数据＋5V", bidir=True, offset=(0, .33))
    box(ax, 10.86, 7.65, 6.4, .9, "Orin NX 载板 · USB 3 主机口", "D4 生成深度；NX 继续做感知、空间与指引")

    box(ax, .65, 5.95, 1.85, .95, "SC0874", "原相机 / CSI 15 pin", "rgb")
    box(ax, 3.7, 5.95, 1.75, .95, "B0091", "相机端延长板", "rgb", True)
    wire(ax, (2.53, 6.42), (3.66, 6.42), "rgb", True, "R1 短排线", offset=(0, .34))
    wire(ax, (5.5, 6.42), (10.82, 6.42), "rgb", True, "R2 HDMI 实体线传 CSI，非 HDMI 视频", offset=(0, .35), bidir=True)
    box(ax, 10.86, 5.95, 2.1, .95, "B0091", "主机端延长板", "rgb", True)
    wire(ax, (13, 6.42), (14.3, 6.42), "rgb", True, "R3 匹配线", offset=(0, .34))
    box(ax, 14.34, 5.95, 2.92, .95, "NX · CAM 口", "驱动 / 调焦 / 线长待验", "rgb", True)

    box(ax, .65, 4.22, 4.8, .95, "按钮＋振动执行件", "按钮触点与电机供电分开；电机不接 GPIO 供电", "control", True)
    wire(ax, (5.5, 4.70), (10.82, 4.70), "control", True, "C2～C4 低速信号 / 执行器线", offset=(0, .34), bidir=True)
    box(ax, 10.86, 4.22, 2.1, .95, "ESP32-S3", "控制器放盒内", "control")
    wire(ax, (13, 4.70), (14.3, 4.70), "control", text="C1 USB数据", offset=(0, .34), bidir=True)
    box(ax, 14.34, 4.22, 2.92, .95, "NX · USB 主机口", "命令 / 状态 / 心跳", "control")

    box(ax, .65, 2.5, 4.8, .95, "近耳发声 / 麦克风安装位", "最终声学组件待选；不把四麦开发板塞进镜腿", "audio", True)
    wire(ax, (10.82, 2.98), (5.5, 2.98), "audio", True, "A3 AUX 发声链待选；镜腿麦克风另行核定", offset=(0, .35))
    box(ax, 10.86, 2.5, 2.1, .95, "XVF3800", "现有 USB 音频测试件", "audio")
    wire(ax, (13, 2.98), (14.3, 2.98), "audio", text="A1 USB数据", offset=(0, .34), bidir=True)
    box(ax, 14.34, 2.5, 2.92, .95, "NX · USB 主机口", "现有喇叭做台架验证", "audio")

    label(ax, .5, 1.65, "P1：配套适配器 → NX 载板 DC IN。电池使用匹配的完整供电链，见图 04。", 13, color="power")
    label(ax, .5, 1.12, "R1～R3 是最大的未闭合项：先短线接 SC0874 验证驱动 / 图像 / 调焦，再加入眼镜到盒子的延长线。", 12, color="rgb")
    label(ax, .5, .58, "线束可并排固定；不代表信号已合成一根 USB。主机端口总供电、插头体积、热与佩戴仍需整机核验。", 11, color="muted")
    save(fig, "02_整机端口接线图")


def rgb_detail():
    fig, ax = setup("03｜保留 SC0874：先短线验证，再做佩戴长线",
                    "SC0874＝Camera Module 3 Wide / IMX708。图中 CAM 指载板相机口；不是 NX 核心模组的任意引脚。")
    label(ax, .45, 9.28, "第一步：桌面短线链（通过后再进入下一步）", 15, weight="bold")
    box(ax, .6, 7.75, 3.4, 1.05, "已有 SC0874 整板", "相机端 15 pin / 1.0 mm", "rgb")
    box(ax, 6.65, 7.75, 4.0, 1.05, "正确针序的 15 转 22 排线", "插头触点方向按实物接口核对", "rgb", True)
    box(ax, 13.3, 7.75, 4.1, 1.05, "参考 NX 载板 CAM0 / CAM1", "实际端口与设备树必须一致", "rgb", True)
    wire(ax, (4.05, 8.27), (6.6, 8.27), "rgb", True, "CSI-2＋I²C＋控制/供电", offset=(0, .33), bidir=True)
    wire(ax, (10.7, 8.27), (13.25, 8.27), "rgb", True, "由载板相机口供电", offset=(0, .33), bidir=True)
    label(ax, .7, 7.18, "先证实：准确载板＋JetPack/L4T＋SC0874 能连续取图；颜色、曝光、调焦和图像时效符合任务。", 12)

    label(ax, .45, 6.48, "第二步：佩戴链（B0091 只延长接口，不替代 Jetson 相机驱动）", 15, weight="bold")
    nodes=[(.6,2.35,"SC0874","15 pin 相机端"), (4.1,2.6,"B0091 头端","短 15 pin 排线"),
           (9.6,2.6,"B0091 盒端","匹配转接与排线"), (14.2,3.15,"NX CAM 口","22 pin 须按载板确认")]
    for x,w,t,d in nodes: box(ax,x,4.91,w,1.0,t,d,"rgb",True)
    wire(ax,(3,5.41),(4.05,5.41),"rgb",True,"R1",offset=(0,.3),bidir=True)
    wire(ax,(6.75,5.41),(9.55,5.41),"rgb",True,"R2 成品铜芯 HDMI 线",offset=(0,.37),bidir=True)
    wire(ax,(12.25,5.41),(14.15,5.41),"rgb",True,"R3 15转22匹配线",offset=(0,.37),bidir=True)
    label(ax,.7,4.36,"线的物理外形是 HDMI；两端都接延长板，绝不能插 NX 的 HDMI / DP 显示输出。",13,color="rgb",weight="bold")

    for i,(title,detail) in enumerate([
        ("高速信号", "CSI 数据差分对＋时钟；使用匹配排线，不用杜邦线手接"),
        ("控制信号", "I²C、使能与供电同走相机链；不能按连接器外形推断针序"),
        ("软件支持", "有 IMX708 驱动与调焦入口；尚未验证本套 SC0874＋NX＋长线"),
        ("待提供实物", "NX 载板准确型号/修订版＋端口照片＋配套排线规格，再冻结插线朝向"),
    ]):
        yy=3.58-i*.66
        label(ax,.7,yy,title,12,weight="bold")
        label(ax,3.0,yy,detail,12)
    label(ax,.7,.49,"短线取图通过 ≠ 长线通过；调焦示例存在 ≠ 现有 Pi 自动对焦可原样迁移。图上不编造接头朝向或载板针号。",11,color="muted")
    save(fig,"03_SC0874彩色相机链路")


def control_power():
    fig, ax = setup("04｜按钮、振动、音频与电源：端口和低速引脚",
                    "GPIO 编号为本轮新控制程序的建议分配，不代表现有固件已配置；按板上 IO4/IO5/IO6 丝印，不按第几脚数。")
    label(ax,.45,9.25,"按钮 / 振动：ESP32-S3 放计算盒，眼镜保留触点与执行器",14,weight="bold")
    box(ax,.6,7.78,3.1,.88,"暂停键 SW1 / 常开触点","一端 GND，另一端接输入", "control")
    box(ax,.6,6.55,3.1,.88,"问答键 SW2 / 常开触点","四脚轻触键先用万用表辨触点", "control")
    box(ax,7.05,6.38,3.6,2.5,"ESP32-S3 DevKitC-1","USB 数据口连 NX；USB 单路供电", "control")
    wire(ax,(3.75,8.22),(7,8.22),"control",text="C2 → IO4 / 按下为低",offset=(0,.28))
    wire(ax,(3.75,7.0),(7,7.0),"control",text="C3 → IO5 / 按下为低",offset=(0,.28))
    label(ax,3.85,7.66,"每路：输入 10kΩ 上拉至 3V3",10,color="control")
    label(ax,3.85,6.46,"建议串 1kΩ；软件消抖 / 线长实测",10,color="control")
    box(ax,12.7,7.78,4.65,.88,"已带驱动的振动模块","IN 需兼容 3.3V；电源按实物额定值", "control",True)
    wire(ax,(10.7,8.22),(12.65,8.22),"control",True,"C4 IO6 → IN",offset=(0,.28))
    box(ax,12.7,6.55,4.65,.88,"额定电源 / 共地","电机电流不经过 GPIO；上电默认关闭", "power",True)
    wire(ax,(15.0,7.48),(15.0,7.74),"power",True)
    label(ax,.65,5.86,"现有马达模块的针序、驱动保护与电流尚未核实；不把裸马达直接接 IO6。",11,color="muted")

    label(ax,.45,5.1,"音频：现有 XVF3800 为测试链；镜腿声学件仍待确认",14,weight="bold")
    box(ax,.6,3.78,3.1,.86,"NX USB 主机口","USB 音频 / 供电", "audio")
    box(ax,6.25,3.78,4.0,.86,"XVF3800 USB-C","板载四麦；不要堵住拾音孔", "audio")
    wire(ax,(3.75,4.21),(6.2,4.21),"audio",text="A1 USB 数据线",offset=(0,.29),bidir=True)
    box(ax,13.1,4.22,4.25,.68,"SPK → 已有 4Ω/5W 喇叭","", "audio",size=11)
    box(ax,13.1,3.18,4.25,.68,"AUX → 匹配的耳机/音频组件","最终近耳播放与回声效果待验", "audio",True,size=11)
    wire(ax,(10.3,4.42),(13.05,4.56),"audio",text="A2 两芯配套线",offset=(0,.30))
    wire(ax,(10.3,4.0),(13.05,3.52),"audio",True,text="A3 3.5mm音频线",offset=(0,-.32))
    label(ax,.65,3.13,"SPK 的两端按板上正负/差分标识连接；不能把任意一端当 GND，也不能接电脑音频输入。",10.5,color="muted")

    label(ax,.45,2.49,"主电源：先用套件适配器；电池输出链单独核对",14,weight="bold")
    box(ax,.6,1.24,4.5,.88,"套件适配器 / 匹配电池输出链","电压、电流、插头和极性必须匹配", "power",True)
    wire(ax,(5.15,1.68),(8.0,1.68),"power",True,text="P1 → 载板 DC IN",offset=(0,.30))
    box(ax,8.05,1.24,4.7,.88,"参考 IO-BASE：9～19V DC","5.5×2.5 插头；按实到载板复核", "power",True)
    box(ax,13.35,1.24,4.0,.88,"电池仍在盒内","输入功率与2h续航待测", "power",True)
    label(ax,.65,.63,"不要接原树莓派 5.1V 电源；不要把 20V PD 直接接 9～19V 载板；USB-C 口不默认是电源输入。",11,color="power")
    label(ax,.65,.17,"互连与相机排线须断电装配；供电和 GPIO 不确定处必须以实物版号、原理图及测量关闭。",10,color="muted")
    save(fig,"04_控制音频与供电接线")


if __name__ == "__main__":
    overview()
    rgb_detail()
    control_power()
    print("Created 3 PNG and 3 SVG wiring sheets.")
