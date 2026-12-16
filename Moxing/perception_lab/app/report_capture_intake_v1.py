"""从接收、整理、技术检查和候选清单生成面向用户的审阅入口。"""

import html
import json
import os
from pathlib import Path

from review_capture_intake_v1 import ROOT, DATA, OUT, digest, write


def main():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((OUT / "technical_audit.json").read_text(encoding="utf-8"))
    technical = {v["file"]: v for v in audit["videos"]}
    candidates_path = ROOT / manifest.get("previous_wechat_candidates_manifest", manifest["candidate_frames_manifest"])
    candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
    video_rows = []
    for item in manifest["items"]:
        if item["kind"] != "video":
            continue
        info = technical[Path(item["original_path"]).name]
        stream = info["video_streams"][0]
        video_rows.append({"id": item["id"], "name": Path(item["current_path"]).name,
                           "seconds": float(info["container"]["duration"]),
                           "wh": stream["oriented_display_wh"], "fps": stream["avg_frame_rate_float"],
                           "codec": stream["metadata"]["codec_name"],
                           "decoded_frames": info["full_video_decode"]["decoded_output_frame_counter"],
                           "description": item["content_description"], "group": item["leakage_group"]})
    total_s = sum(x["seconds"] for x in video_rows)
    table = "\n".join(f"| {v['id']} | {v['description']} | {v['seconds']:.1f}s | {v['wh'][0]}×{v['wh'][1]} / {v['fps']:.2f}fps |" for v in video_rows)
    report = f"""# 首批现场素材接收与使用建议

整理日期：2026年11月1日。结论：这批素材可以进入室内/半开放走廊的试标和失败回归，已整理原件并选出34张无标签候选；没有开始训练。缺少独立验证/测试场地和完整场景覆盖，不能把一批同场地视频拆成三套独立数据。

本页保留首次微信版6视频＋13图片的接收记录。随后手机10原片已对应、新4段C栋/C201弱光和教室内容已分组，当前候选升级为46张原片PNG；以[最新原片整理报告](../phone_sources_v1/原片对应与补拍整理.md)为当前进度，下方早期补采需求不再作为重复索取已收到素材的要求。

## 实际收到与检查

- 原接收目录共6段视频、13张图片，合计108,242,072字节；另保存用户后来提供的1张手机设备截图作为证据。
- 6段视频完整解码6/6通过，累计{sum(v['decoded_frames'] for v in video_rows)}帧，容器时长合计{total_s:.2f}秒（约7分8秒）；13张图片完整解码13/13通过。没有SHA256完全重复组。
- 6段均有音轨。本任务未收听或转写音频，原视频音轨原样保留。
- 19个原接收文件已移动并改名，逐文件SHA256一致；没有转码、裁剪、拉伸或删除原件。设备截图从用户附件位置复制，未移动微信目录原件。
- [集中浏览页](review.html)、[技术检查](technical_audit.md)、[旧名与新名对应](rename_map.csv)、[数据清单](../../data/xiamen_capture_v1/manifest.json)。

## 用户确认与仍未知的信息

视频为校园教学楼C栋，同一天拍摄；手机Redmi Note 12T Pro；镜头离地约155或170厘米。各视频具体使用哪个高度、确切拍摄日期和镜头俯仰角尚未逐段说明，不能从接收日期或文件名补造。

用户确认经微信发送时没有选择原图/原文件，并认为存在压缩。现存文件的分辨率、帧率已实测；没有手机原件对照，不能确定实际缩放/重编码链路和损失程度。文件creation_time及图片设备/日期EXIF均缺失，手机型号和高度来自用户陈述及设备截图，不是EXIF核验。

用户补充“大部分厕所标志照片在万达广场拍摄”。P003～P013按视觉相近的商场标志组保守关联，不将该陈述升级为每张都已确认地点/日期。P002与校园栏杆场景相近，保守关联到C栋组以防泄漏，照片本身没有逐张来源确认。

## 六段视频的用途

| 编号 | 画面内容 | 时长 | 实际显示尺寸/平均帧率 |
| --- | --- | ---: | --- |
{table}

V001/V005的收到版本为540×960，其他4段为720×1280；均为竖幅。V005有可见转头模糊，V006部分接近椅子的画面也有运动退化，保留作对照。亮度较低的楼梯片段不等同于完整的真实弱光覆盖。摆放椅子说明视觉障碍情况，没有深度和宽度标定，不能把图像标成已经证明可通过/不可通过。

## 已整理目录及other取舍

原件统一放在 `data/xiamen_capture_v1/`：

- `raw/videos/`：6段主要视频，命名为V001～V006＋可见场景描述。
- `raw/photos_support/`：4张辅助图片。P002用于栏杆/孔洞；P003用于平地印刷图案负例；P005/P008用于反光铺装及周围边界。地贴提示“小心地滑”不证明地面此刻确实湿滑，也不提供摩擦系数。
- `other/camera_ui/`：P001相机界面截图，不进入感知训练。
- `other/similar_views/`：P004/P006/P007/P009的相近地贴视角，暂缓优先标注，不删。
- `other/signs/`：P010～P013主要拍上方吊牌，留作未来标志任务。本聊天不由此扩展OCR或问答模型开发。
- `other/device_info/`：手机信息截图，只作为设备记录。

other中共9张原接收图片，加1张后来提供的设备截图；不是判定它们无用，更不能把相近连拍算作独立场次。

## 分组后选择的候选帧

在选择候选前，6视频已整体指定为 `campus_C_same_day_01` 训练/开发候选组；同走廊、同一天、同批摆放变化不随机跨训练/验证/独立测试。万达标志组也不拆分近似连拍。当前正式验证集与独立测试集均未建立。

从6视频按事件和视角选出34张PNG候选，保留源文件摘要、请求时间、实际解码时间、帧号及尺寸；PNG重新读入与解码像素34/34一致。候选没有语义标签，其中2张单独标为运动模糊对照，需确认能可靠标注的区域。见[候选总览](candidate_frames_contact.jpg)及[逐帧清单](../../data/xiamen_capture_v1/annotation_candidates/campus_C_same_day_01/frames_manifest.json)。

现在可从这些候选中开始第一轮校园场景标注；不能直接拿视频帧数或34张候选声称已具备200～300张多场次精标数据，更不能直接启动训练。手机素材也不替代最终眼镜相机、深度对齐或空间验证。

## 输入适配注意事项

本批竖幅画面保持原比例。若直接套用目前固定640×480的横幅部署输入，9:16视频有效画面约为270×480，其余为补边；这只是尺寸计算，尚未对本批完成模型或CM5测速。不能为了填满输入裁掉上下画面或拉伸图像。

后续补拍宜优先横屏、自然朝前、保留左右环境，并提供手机原文件；最终输入还需与眼镜RGB视场和训练配置一起确认。现有竖屏素材仍有训练/回归价值，不要求全部重拍。

## 最值得补充的素材

1. **优先补手机原文件，尤其V001走廊楼梯长片、V005转头片段。**用USB复制或作为文件传送；这是重新传输，不是要求重录。原件与微信副本属于同一来源组，不能跨集合。
2. **真正较暗但能安全拍摄的通道，1段20～40秒。**现有影片主要为白天半开放走廊与光照变化，没有足够明确弱光场景。
3. **教室内部通道，以及另一处不重合的走廊/房间，各1段20～40秒。**保留空通道、椅子/纸箱和周围地面。新场地先登记完整批次，分别讨论验证与独立测试用途，不提前混入训练。若室内训练也要使用该房间，需另补未参与训练的房间作独立测试。

以上不需要继续大量拍同一走廊或同一地贴。下一批尤其需要不同房间/场地，而不是更多相邻帧。没有深度/IMU文件就继续记为未提供，不要求此次用手机补造测距。

## 本轮未做与复现

未运行新模型推理或训练；未生成语义标签；未启用摄像头/麦克风；未把图片上的指示牌或文字当作用户操作指令；没有输出距离、通行结论或行走指令。主方案未改。

`review_capture_intake_v1.py`只生成接收质检预览，`organize_capture_intake_v1.py`按固定清单整理且核对摘要，`select_capture_candidates_v1.py`拒绝覆盖已有候选清单。`report_capture_intake_v1.py`可从现有清单重建报告和浏览页。技术完整解码已完成，不重复跑完整检查；历史技术日志保留检查时原路径，搬移后使用rename_map对应新路径。
"""
    (OUT / "素材接收与使用建议.md").write_text(report, encoding="utf-8")
    head = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>校园现场素材接收检查</title><style>body{font:16px system-ui;max-width:1200px;margin:24px auto;padding:0 16px;line-height:1.65;color:#223}img{max-width:100%;height:auto}video{max-height:600px;max-width:100%}section{margin:32px 0;padding-top:16px;border-top:1px solid #ddd}.note{background:#eef5ff;padding:16px}table{border-collapse:collapse}td,th{border:1px solid #ccd;padding:7px}a{color:#145caa}</style>'
    parts = [head, '<h1>首批现场素材｜6段视频＋13张图片</h1>',
             '<p class="note">6视频与13图片技术读取通过；手机红米 Note 12T Pro、约155/170厘米高度来自用户确认。原件已整理且摘要不变。6视频全部同C栋同日组，仅作训练/开发候选；没有独立测试集、没有语义标签，未训练。</p>',
             '<p><a href="素材接收与使用建议.md">使用建议与补采清单</a> · <a href="rename_map.csv">旧名/新名对照</a> · <a href="technical_audit.md">技术检查</a></p>',
             '<p class="note">本页为首次微信版接收记录；后续已升级手机原片、补齐暗走廊/C201，当前46候选见<a href="../phone_sources_v1/review.html">最新原片与补拍浏览页</a>。</p>',
             '<p>跳转：' + ' · '.join(f'<a href="#{v["id"]}">{v["id"]}</a>' for v in video_rows) + ' · <a href="#photos">图片取舍</a> · <a href="#candidates">候选帧</a></p>']
    for item in manifest["items"]:
        if item["kind"] != "video":
            continue
        v = next(v for v in video_rows if v["id"] == item["id"])
        url = os.path.relpath(ROOT / item["current_path"], OUT).replace("\\", "/")
        parts += [f'<section id="{item["id"]}"><h2>{item["id"]} · {html.escape(item["content_description"])}</h2><p>{v["seconds"]:.1f}秒 · {v["wh"][0]}×{v["wh"][1]} · {v["fps"]:.2f}fps · 同组开发候选</p><img src="{item["id"]}_contact.jpg" alt="视频质检位置对照"><details><summary>查看原视频（默认静音，不自动播放）</summary><video controls muted preload="none" src="{url}"></video><p><a href="{url}">原视频文件</a></p></details></section>']
    parts += ['<section id="photos"><h2>13张图片的取舍</h2><p>保留为辅助标注：P002、P003、P005、P008。其他9张进入other；照片不是独立采集场次数。</p><img src="photos_contact.jpg" alt="13张图片接收总览"><ul>']
    for item in manifest["items"]:
        if item["kind"] != "photo":
            continue
        url = os.path.relpath(ROOT / item["current_path"], OUT).replace("\\", "/")
        role_label = "保留为辅助标注素材" if item["role"] == "annotation_support" else "放入other，暂缓使用"
        parts += [f'<li><a href="{url}">{item["id"]}</a> · {html.escape(item["content_description"])} · {role_label}</li>']
    parts += ['</ul></section><section id="candidates"><h2>34张无标签候选</h2><p>先固定C栋整组为训练/开发候选，再按事件选帧；其中2张为运动模糊对照。暂不能开训。</p><img src="candidate_frames_contact.jpg" alt="34张候选帧"></section>',
              '<p>优先补：重点视频手机原件、真实弱光、教室内部和另一独立场地。见使用建议，不需要把同一走廊重复拍很多次。</p></html>']
    (OUT / "review.html").write_text("\n".join(parts), encoding="utf-8")
    write(OUT / "content_review.json", {"reviewer":"Codex图像审阅，不是人工语义真值", "video_summaries":video_rows,
          "total_container_duration_s":total_s, "core_photos":["P002","P003","P005","P008"],
          "unlabeled_candidates":len(candidates["items"]), "independent_test_groups":0,
          "gaps":["手机原文件对照","真实弱光","教室内部","独立验证/测试场地","有效深度与标定"]})
    print(json.dumps({"report":str(OUT / "素材接收与使用建议.md"),"review_page":str(OUT / "review.html"),"video_seconds":total_s},ensure_ascii=False))


if __name__ == "__main__":
    main()
