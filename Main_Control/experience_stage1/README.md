# 阶段一独立回放与验证

2026 年 11 月 17 日。最新一轮已在 Orin NX 接通队友真实模型的后台辨认、同批历史彩深告知及静音 TCP 输出。纸箱辨认约1.84秒，通用首句保持同一帧生成；另有垃圾桶、灭火器、椅子三个命名小样。盒端16项回归通过，实体耳机、自动换物身份及真人追问待验。[最新异步接合结果与复现](异步视觉接合结果.md)。下文保留此前电脑回放结果。

## 当前验收入口

[阶段一原地验收说明](阶段一验收准备.md)包含待机页、开始/暂停/继续/追问/结束、耳机准备及观察条件。最近同入口文件回放中，NX模型约2.20秒返回纸箱，通用告知与软件追问都取得完整静音回执；25项检查通过。实际现场画面、耳机实听与真人口令等待用户启动。电脑测试数据、缓存和结果已归入本模块。

## 实际输入与结果

| 验证 | 实际结果 | 证据 |
| --- | --- | --- |
| 同批真实彩深回放，共 225 帧 | 叠箱 75 帧中 73 帧确认中央近表面受阻，只交付一次通用告知到文件出口。前后两段地面各 75 帧均为未知，没有障碍命名。两段各一次“当前看不清前方”。 | [逐帧原件摘要、判断与交付](results/real_replay/frames.jsonl) · [汇总](results/real_replay/summary.json) |
| 当前真实轻量模型推理 | 三张叠箱 RGB 均无候选。佩戴第 3439 帧有两把椅子候选，正中候选分数 0.629，侧边 0.310。GPU 电脑热推理小样约 26–186 毫秒，第一张含初始化约 1006 毫秒。 | [实际候选与图像摘要](detector_probe.json) |
| 已存佩戴 RGB-D 的 26 帧 | 从原深度重新计算，第 3439 帧选“前方有椅子”。近表面支持点约 97.8% 位于正中候选框，侧边框 0%。另有两次未知状态告知。 | [逐帧几何、判断与文件出口](results/wearable_full_replay/summary.json) |
| 定向软件回归 | 9 项通过，包含原位换物后拒绝旧名称、同物去重、晚到名称不再主动播报、过期、旁侧标签、旧来源轮次、未知提示去重和缺音频失败。身份由测试输入给定。 | [测试输出](results/policy_tests.txt) |

叠箱和地面素材是历史低机位采集，只用于算法对照。佩戴素材来自此前真实佩戴的一轮，本轮读取的是保存文件。最初只使用本地三张稀疏关键帧时，中央近物连续证据不足，结果为未知；随后找到并改用已有 26 帧完整片段。前一次结果保留在 [稀疏帧结果](results/wearable_replay/summary.json)。

## 代码与运行方法

- [replay.py](replay.py) 读取已有 ZIP 原始彩深和日志，调用现有 FrontSurface，再接告知策略及文件 PCM 出口。
- [policy.py](policy.py) 根据来源时效、物体身份和关联后的名称选句，完成功能交付后去重。
- [probe_detector.py](probe_detector.py) 复用现有权重、YOLOE 预测器和感知独立环境，检查真实 RGB。
- [replay_wearable.py](replay_wearable.py) 复算佩戴深度，并以同图检测候选及历史外参检查名称对应的位置。
- [prepare_audio.py](prepare_audio.py) 按已选晓晓音色在线预生成四句固定音频，此步骤已执行。后续读取 WAV 可离线进行。
- [test_policy.py](test_policy.py) 定向回归检查。[代码摘要](results/code_manifest.json)记录本轮版本。

在项目根目录运行以下命令。每轮结果使用新目录，已有证据目录会拒绝覆盖。

```powershell
& C:/Users/Amy/AppData/Local/Programs/Python/Python311/python.exe -B Main_Control/experience_stage1/test_policy.py
& C:/Users/Amy/AppData/Local/Programs/Python/Python311/python.exe -B Main_Control/experience_stage1/replay.py --out Main_Control/experience_stage1/results/next_replay
```

完整佩戴复算入口为 replay_wearable.py，原件和本轮候选位置写在脚本中。再次运行前将其中 out 改为一个新的证据目录。检测器检查可用 Moxing/perception_lab/.venv/Scripts/python.exe 运行 probe_detector.py，输出 detector_probe.json。该候选文件供固定样例复算，不能作为实时识别接口。

## 语音输出与当前缺口

已生成 [通用障碍语音](assets/obstacle.wav)、[椅子语音](assets/chair.wav)、[箱子语音](assets/box.wav)和[未知状态语音](assets/unknown.wav)。本地文件出口核对 WAV 摘要并读完整 PCM，回执中的 completed 仅指文件读取完成，start_basis 明确为 file_read。没有声卡起播或用户实听证据。现有唯一真实播放器路径为 Main_Control/guidance_control/serve_live_output.py，盒端连接超时，本轮未接入该服务。

名称选择在离线回放时使用重新计算的事实和本轮保存的同图候选，原日志的播放回执没有用于新台词。佩戴投影借用了历史同内参外参，本轮未重读 SDK 或独立核标定精度。0.6 分数和 0.8 支持比例均为明确的开发选值，还需换实例验证。

当前深度方法沿用中央相对近表面的试验窗口及旧 1.2 米开发距离。它可能把近地面或缺少侧面参照的区域留为未知，覆盖范围之外也不会给出结论。实时有效视野、提前量、测距误差和行走反应均待后续验证。

障碍段身份在本轮由存档分组给定，自动发现原位换物和跨帧身份连续性尚未实现。测试验证的是身份变化后旧结果被拒绝，不能据此认定实际设备已能自动区分所有换物。后台视觉模型请求已在最新盒端回放中接通，纸箱等名称有真实推理结果。软件模拟追问可以读取该目标的候选名称，真实口头追问仍待验。详见上面的最新结果。

下一步在阶段一内验证自动目标身份及真实语音控制，由用户安排有人保护的原地实听。每次结果仍需保留真实输入、实际台词和播放回执，阶段二等待用户另行确认。
