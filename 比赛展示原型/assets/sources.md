# 比赛展示素材来源

全部资源路径以比赛展示原型/index.html为基准。data.js定义globalThis.DEMO；本目录只放已存素材的副本和可读深度图，不连接设备、不运行识别模型。现有logo.png未改。

## 同一佩戴采集会话

源目录：Main_Control/integration/results/wearable_first_20261115/classroom_live_20261115T064209Z_62d5。三帧都来自同一session/epoch，640×480原彩色JPEG与I;16原Z16均按原字节复制。数据事实取该目录events.jsonl中同seq的observation和audio；音频计时另与Main_Control/integration/results/wearable_first_20261115/review/first_walk_audio_audit.json核对。

| seq | 原深度帧/彩色帧 | 深度原像素bbox | 近表面轴向深度 | 设备文字 | 实际音频回执 | 观测→播放开始 / 已播放 |
| --- | --- | --- | --- | --- | --- | --- |
| 3435 | 3434 / 3437 | 无 | 未确认 | 正在补充观察，通路仍待确认 | 无 | 无 |
| 3439 | 3438 / 3441 | [323,320,357,395] | 1.176米 | 前方近处有障碍，请停下。 | 停！started→completed | 212.3 / 392.8毫秒 |
| 3580 | 3579 / 3582 | [282,429,359,453] | 0.883米 | 前方近处有障碍，请停下。 | 停！started→cancelled | 98.8 / 64.2毫秒 |

bbox和深度值来自observationRecovery.frontSurface，坐标属于深度原像素；它不是彩色图框、椅子身份、脚前距离或完整通行许可。所有帧的movementPermission为false。data.js中的capturedAtLocal按原深度SDK timestamp_domain.global_time转UTC+8，offsetS以本会话首观察帧的原深度SDK时间为0；并保留box的observedNs单调时钟。会话名称里的UTC只是批次名，未用于推算每帧时刻，也未使用文件修改时间。

原Z16的设备深度尺度为0.0010000000474974513米/原值。派生深度PNG只着色，不改数值结论：0和65535用深灰表示缺测，其余有效读数按0.3–4.0米橙近蓝远色标显示；色标之外截到两端颜色，不能将其当缺测。原Z16分别保留为f3435_z16.png、f3439_z16.png、f3580_z16.png。

f3439_rgb_audited_overlay.png是640×480透明叠层，只调用既有first_walk_audio_audit.py中的project_close_points和已存11月13日深到彩外参。复核框内1340个近差点、其中1326个投到彩色画内，叠层有1326个非透明像素；黄色点不是手工框或三帧叠加。3435/3580没有已核彩色点坐标，overlay为null，仅可把原bbox画在深度图。

## 独立空间素材

原采集：Scene_Capture/captures/20261109_165408/capture.json，created_local为2026-11-09T16:54:08.109465+08:00；f00055原深度SDK时刻为2026-11-09T16:54:38.461+08:00。gaussian_f00055.png按原字节复制自reconstruction/fit/eval_2100/f00055.png，是该批真实RGB-D离线重建的高斯评估渲染，SHA-256为782ac5618eee4d8a387de84ee06f893d49a2e1bc75f1f188eaab2bfd0a63d4db。对照scene_rgb_f00055.png是原RGB，SHA-256为1a9160d2b49ec581c355efc4b1c7e81a099f609683f5da86f8b741d37622b661，两者并非同一文件。

pointcloud_gaussian_comparison.mp4直接复制自同批comparison/点云与高斯同轨迹对照.mp4；本机ffprobe读到H.264 High、yuv420p、960×438、10fps、5.0秒，SHA-256为ff0f5716d74cad343b68c1ac38d5cd9f59f1cf474b584ea88cda308812d27dc6。它是11月9日独立场景的离线同轨迹比较，不与11月15日佩戴帧同步，也不是实时高斯或真实行走能力证明。

本目录build_assets.py可从上述源文件重建副本和data.js；不会写源目录。三帧原彩色/Z16的SHA-256另外写在data.js各帧sourceSha256字段，展示页无需自行猜来源。
