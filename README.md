# 小鹿 · AI 眼镜

面向盲人和低视力佩戴者的辅助出行研发项目。眼镜端用 RealSense D435i 观察环境，随身的 Orin NX 计算盒负责测距、风险判断和提示。当前先把预览、问景、追问距离和近物提醒接入一次连续会话，后续再验证短路线和受控绕障。

## 研发状态 · 2026 年 12 月 16 日

整合版 P0 已在电脑上用合成输入和静音播放器联测。此前的独立实听试验没有触发提醒。新版仍需验证真实感知、完整语音、实际听感和退出恢复。当前版本不得用来指挥真人行走。

[整机主方案](Big_idea/AI眼镜校园导航、行走引导与避障主方案.md) · [整合版验证](Big_idea/验证记录/整机联调/B②/小鹿整合/验证结果.md) · [近物检测与漏报排查](Big_idea/验证记录/整机联调/B①/小鹿感知/验证结果.md) · [资料与复现范围](docs/资料与复现范围.md)

## 获取整套工程

需要 Git、Git LFS，以及总仓库和两个私有子仓库的读取权限。首次克隆请使用较短的目录路径，并递归取回子模块。GitHub 的 ZIP 下载不包含子模块内容。

```sh
git lfs install
git -c core.autocrlf=false clone --recurse-submodules https://github.com/Amy-Mylin/AI_Eyes.git
cd AI_Eyes
git -C A_Eyes_Online lfs pull
python tools/check_checkout.py
```

如果已经克隆了总仓库且没有本地修改，可先运行 `git -c core.autocrlf=false submodule update --init --recursive`，再执行上面的 LFS 下载与校验。关闭自动换行转换是为了保留开发记录所用的逐字节指纹。子模块固定在经过记录的提交上，便于复现同一版工程。

## 选择入口

| 你要做的事 | 从这里开始 |
|---|---|
| 看目前计划和实测边界 | [唯一现行主方案](Big_idea/AI眼镜校园导航、行走引导与避障主方案.md#xiaolu-review)、[项目进度记录](项目进度记录.md) |
| 开发小鹿联网版 | [A_Eyes_Online 固定版本](https://github.com/Amy-Mylin/A_Eyes_Online/tree/e310d7ae10ae47b32bf438d0d0d690c0be5eb3cc)、[感知与整机分工](Big_idea/AI眼镜校园导航、行走引导与避障主方案.md#xiaolu-p0) |
| 查看原始能力和可复用模块 | [问景与测距复用](Big_idea/AI眼镜校园导航、行走引导与避障主方案.md#xiaolu-reuse)、[交互方案](Moxing/interaction_lab/离线AI伙伴模型训练与部署方案.md) |
| 研究空间判断、路线和引导 | [空间检查](Main_Control/spatial_check/README.md)、[路线导航](Main_Control/route_navigation/README.md)、[早期整合](Main_Control/integration/README.md) |
| 研究感知模型和体型 | [感知工程](Moxing/perception_lab/README.md)、[体型模块](https://github.com/Amy-Mylin/ai-eyes-body-model/tree/eacf840bd1e4967519f167bb74249b3e38234bd7) |
| 查阅硬件和结构 | [镜架及标定](Mo_eyes/眼镜硬件尺寸与结构设计主方案.md)、[计算盒](Mo_eyes/compute_box_20261109_v1/README.md)、[设计图](Big_idea/设计图/) |
| 查阅场景采集与演示 | [场景采集](Scene_Capture/采集步骤.md)、[可视化大屏](AI_Visualization/README.md)、[比赛展示原型](比赛展示原型/打开说明.txt)、[演示材料](PPT/) |

根目录 `Main_Control/` 包含空间、路线、传感器及历史集成工程。当前联网版的运行代码在子模块 `A_Eyes_Online/Main_Control/`。涉及历史方案、临时测试页或本地绝对路径时，以主方案标明的版本和适用范围为准。

## 不使用实体设备的检查

建议使用 Python 3.11 和支持 Web Crypto 的 Node.js。完整性检查仅需 Python 标准库和 Git。下面的近物和音频联测需要对应的运行依赖，可在独立的 Python 环境中安装。

```sh
python -m pip install numpy scipy opencv-python-headless aiohttp
python -I -B -X utf8 A_Eyes_Online/联网链路测试/整机联调/小鹿整合/verify_p0.py --full-clip
node A_Eyes_Online/联网链路测试/整机联调/小鹿整合/verify_browser.cjs
```

用例采用合成彩深画面、预设目标与内存音频节点，核对同源取帧、打断、提醒去重和失效撤销。实际相机、联网模型与扬声器的运行条件见[现场验证要求](Big_idea/AI眼镜校园导航、行走引导与避障主方案.md#wearer-questions)。不要为验证下载是否完整而运行部署或设备启动脚本。
