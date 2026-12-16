# 同机感知快照读取

生产进程用 `SnapshotServer(feed)` 包裹现有 `ObjectFeed`，`server.address` 给出 `127.0.0.1` 的本次随机端口。每次新 run 调用 `server.begin_run(run_id)`；原槽发布和终态仍由生产进程负责。客户端使用 `SnapshotReader(server.address).read()` 获取本次结果。真正的空间模块须检查帧、深度和标定，不能凭物体轮廓给通行许可。

有效读取结果带 `valid_until_monotonic_ns`，采用客户端单调时钟。同一 `(session, seq)` 重复返回时，截止点只能保持或提前；`current()` 过期后仍保留该限制，不会因旧帧再次到达而续期。下游在周期处理或等待期间调用同一个 reader 的 `current()`；到截止点即返回 `available=false, frame=None`，无须等待下一次网络请求。旧 `read()` 返回对象只作历史记录，不能缓存后用于后续判断。请求失败或端口切换会立即清空当前结果。请求整体超时默认 250ms，含连接、发送和所有分段接收；不能用每片 TCP 数据续长时限。刷新间隔应小于 300ms，视业务负载留余量。

最小双读取者联调：生产进程启动服务并记录其 `server.address[1]` 后，在两个独立终端各运行一次以下命令（替换实际端口）。这两个进程只读摘要，不代替空间或大屏模块验收。

```powershell
cd E:/AI_Eyes/Moxing/perception_lab
.venv/Scripts/python.exe app/perception_v1_transport/watch.py --port 端口 --seconds 5
```

运行回放验证：

```powershell
cd E:/AI_Eyes/Moxing/perception_lab
.venv/Scripts/python.exe app/perception_v1_transport/replay_verify.py verify
```

回放取 N06V02 已存真实模型消费者结果，保留源 PTS 并重新生成本次接收时间。服务端与读取者是不同 Python 进程。原始结果在 `results/perception_v1_transport/verification.json`。大屏现有展示协议限制 polygon 点数，不能把压缩的展示轮廓反送空间；本适配保留全部原图轮廓。

## 大屏 v1 离线负载校验

`display_v1.py` 只在快照仍有效、展示已授权、同源图片与 run/frame/尺寸/源 PTS 匹配时产生 `frame` 和 `perception` 负载。图片先于识别事件提交；本文件不发送 HTTP。N06V02 回放验证会从 SHA 匹配的原片解码同帧，保存当前测试时间的 `mode=test` 负载，并调用大屏仓现有 TS Zod schema 和 `StateStore` 离线验收：

```powershell
cd E:/AI_Eyes/Moxing/perception_lab
.venv/Scripts/python.exe app/perception_v1_transport/verify_display_v1.py
```

结果在 `results/perception_v1_transport/display_v1_verification.json`。这里每个对象只投影一个最多 64 点的展示轮廓；完整多轮廓仍留在原感知快照，空间侧不能读取展示简化结果。当前大屏画面及识别结果的 UI 时效是 3000ms，`useDashboard` 每 500ms 更新时间；其显示撤销口径须由大屏维护方与主控确定如何满足感知 300ms 时效。本测试没有启动大屏服务、注入事件或验证浏览器实际显示。
