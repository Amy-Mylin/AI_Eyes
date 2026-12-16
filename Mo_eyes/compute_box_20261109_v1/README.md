# 腰盒集成与供电验证准备 v1

当前版本：2026-11-09 Cager方案。目标是用现役NX16/C1201、现有Cager PDC65-6和已购15V取电头，完成可检查的占位设计、真实历史日志分析及现场验收准备。它是软件和设计交付，不是电池供电或佩戴通过。

## 先看这些

- [当前Cager内部布局](cager_layout/views/01_layout.png)、[剖面](cager_layout/views/02_section.png)、[同源CAD爆炸图](cager_layout/views/03_exploded.png)。
- [供电条件、负载预算和集中测量流程](供电与集中测量.md)。
- [主控可读交付状态](results/delivery_status.json)、[真实历史日志结果](power_tool/results/real_idle_summary.json)、[仅合成逻辑测试](power_tool/results/synthetic_logic_only/synthetic_test_report.json)。
- [Cager参数](cager_layout/parameters.json)、[可编辑建模源](cager_layout/build_cager.py)、[装配STEP](cager_layout/exports/Cager_layout_PLACEHOLDER.step)、[几何检查](cager_layout/geometry_check.json)。

## 当前设计和证据边界

Cager真实长宽厚、质量、接口中心都未量测，事实字段保持null；参数中100×200×50mm只是工作占位，不是照片推测值。电池长边竖直，板卡靠背布置、散热朝外的候选方向用于减小向腰外突出。供电接头、线弯、止拉、带架及维修区域同样用显式假设，实物测量后重建。请以几何结果的当前数值为准，不能把盒体计算尺寸当制造尺寸。

照片能证明铭牌写222Wh电芯标称、5V条件175Wh额定容量，以及C1的15V/3A档位；不能证明15V可用电量、连续45W或两小时续航。当前供电路径为C1→C-C短线→固定15V取电头→DC5521，不使用20V直连或USB接交流八字口。

头腰数据线各自接入：D435i USB3、SC0874 J20及待核长线配套、必要音频/控制线，物理成束而不混为单一接口。盒端止拉承担外线牵拉，电池/主板重量由腰部固定承担。实际穿戴线束长度与长期信号稳定性仍待现场。

底部SSD、完整NX/散热、插件和工具域都须计入占位。壳体/盖/托盘/带架仅供几何检查；STL通过、STEP有效、无体积干涉均不等于实际紧固、抗拉、防摔、散热或佩戴通过。实体样件需在材料/壁厚/螺纹/隔热和关键实物配合核对后才加工，正式开模未安排。

## 本地运行

复用已存在的CadQuery环境，不装依赖、不改系统。日志分析代码使用Python标准库，不需要CAD、网络或GPU。

```powershell
$boxPython = 'E:/AI_Eyes/Mo_eyes/历史归档/wearable_design_v1/.venv-cad/Scripts/python.exe'
& $boxPython 'E:/AI_Eyes/Mo_eyes/compute_box_20261109_v1/power_tool/power_log.py' analyze --tegrastats 'E:/AI_Eyes/Mo_eyes/compute_box_20261109_v1/evidence/power_precheck_20261109/idle_tegrastats.txt' --out 'E:/AI_Eyes/Mo_eyes/compute_box_20261109_v1/power_tool/results/real_idle_summary.json'
& $boxPython 'E:/AI_Eyes/Mo_eyes/compute_box_20261109_v1/power_tool/check_logic.py'
& $boxPython 'E:/AI_Eyes/Mo_eyes/compute_box_20261109_v1/cager_layout/build_cager.py'
& $boxPython 'E:/AI_Eyes/Mo_eyes/compute_box_20261109_v1/cager_layout/render_cager.py'
```

[工具专属说明](power_tool/使用说明.md)给出CSV和Linux被动记录命令；[建模说明](cager_layout/使用说明.md)给出坐标、参数和拆装边界。当前未部署盒端，代码和结果的拟用模块路径为`/home/mylin/Desktop/Eyes/compute_box/`，固定配置拟用`/home/mylin/Downloads/peizhi/compute_box/`，由主控在统一迁移完成后核对。本轮不访问或争用盒端设备。

## 主控读取方式

先读`results/delivery_status.json`获取版本、结果相对路径和physical_statuses；再读`compute-box-power-summary/1`结果。不要把`analysis_valid`、`ANALYZED`或`PROVISIONAL_PASS`当成真实供电验收；它们分别是数据可分析和探索性诊断结果。合成日志在专属目录并标明证据类别，不能用于实际续航结论。发生过失败后，即使有recovery，也保留本轮失败。

真实历史输入是同日15秒窗口中14条空闲软件遥测：VDD_IN均值5.352857W、tj最高50.093℃；当时原适配器供电、D435i未连接。只有这项已有盒端历史事实，当前没有完整DC仪表记录、实际电池运行、热稳定或佩戴证明。模组功率不得替代整机功率。

## 集中待现场项

1. Cager与取电头三维/质量/接口、主板双面高度/SSD/孔位与真实风向。
2. 取电头到货SKU、固定15V、极性、断电重连和线材3A条件。
3. 外部DC测量点、采样率、温度探头及阈值来源；主控实际负载/版本/功能回执。
4. 开机/连续负载与两小时供电、低电量处理、壳体内外温升及腰间固定。
5. 线束弯折/插拔/止拉、眼镜到腰部的活动余量和实物拆装。

这些事项由主控一次集中安排，不要求用户逐项来回配合。

## 历史文件与执行配置

根目录原`build_compute_box.py`、`parameters.json`、`exports/`、`views/`属于VB155旧研究，不代表Cager装配。旧说明和比价原记录保存在`evidence/before_cager_revision/`；已有真实数据不改写。当前入口均使用本页上方的`cager_layout/`与`power_tool/`链接。

本轮编码、参数化建模及执行验证实际委派同一个GPT-6 Sol执行代理，reasoning=xhigh；本聊天负责关键方案和复核。主控指定本聊天为GPT-6 Astra/xhigh，但本聊天没有读取模型设置的工具证据，因此不把指定值写成已独立核实的运行配置。
