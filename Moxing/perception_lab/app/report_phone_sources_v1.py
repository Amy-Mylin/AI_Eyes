"""汇总原片关系、用户确认分组及候选清单，保持原始技术日志可追溯。"""

import html
import json
import os
from pathlib import Path

from review_capture_intake_v1 import ROOT, DATA, write

OUT = ROOT / "results/phone_sources_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    review = read(OUT / "source_review.json")
    registry = read(DATA / "phone_source_registry.json")
    master = read(DATA / "manifest.json")
    frames = read(ROOT / master["candidate_frames_manifest"])["items"]
    audit = read(OUT / "technical_audit.json")
    metadata = registry["user_reported_supplement_metadata"]
    assert len(frames) == 46 and all(f["wh"] == [1080, 1920] and f["label_status"] == "unlabeled" for f in frames)
    table = "\n".join(f"| {p['old_id']} | {Path(p['phone_path']).name} | {p['duration_delta_s']:+.3f}s | 4处画面已审阅，归同源组 |" for p in review["pairs"])
    new_table = "\n".join(f"| {x['id']} | {Path(x['phone_path']).name} | {x['description']} | {x['duration_s']:.1f}s |" for x in review["new_items"])
    jobs = []
    for source, t, reason in [("V004",25.3,"校园走廊地面与栏杆"),("V006",55.0,"近处椅脚、静态实体与地面边界"),
                              ("V001",58.6,"台阶、平台分界及扶栏"),("V009",0.2,"C201弱光可见区与ignore规则")]:
        item = min((f for f in frames if f["source_id"] == source), key=lambda f:abs(f["requested_time_s"]-t))
        jobs.append({"candidate_id":item["id"],"path":item["path"],"source_id":source,
                     "purpose":reason,"status":"queued_not_annotated","human_ground_truth":False})
    write(DATA / "annotation_candidates/campus_first_four_queue.json",{"items":jobs,"schema":"pilot-v0.2","labels_created":0})
    diagnosis_path = OUT / "dts_170028_diagnosis.json"
    diagnosis_note = "4段原片在初次null输出端出现重复/非单调DTS提示，已保存原始日志；技术检查的完成解码和无错误状态分开记录。代表文件的输入时间基诊断另行保留，不能把输出端提示直接当作像素损坏。"
    if diagnosis_path.exists():
        diagnosis_note += "代表文件170028的输入PTS/DTS单调；明确保持输入1/90000时间基后1212帧输出完成且无错误，确认该文件的首次提示来自null输出1/30时间基舍入，而非已发现的像素解码错误。其他3段未追加诊断，不能自动套用。见[单文件诊断](dts_170028_diagnosis.md)。"
    text = f"""# 手机原片对应与补拍整理

更新日期：2026年11月1日。已完成6组原片/微信对应、4段补拍的内容审阅和用户分组确认；46张原片候选待标注，未开始训练。

## 原片与微信版本

已以唯一时长配对及每对4处真实画面确认同一录制来源，共24处画面对照。原片和微信副本不是字节重复，也不要求相近时刻像素完全一致；手机变帧率、压缩和微小时差均保留。原片全部按旋转信息正确解码为1080×1920，未把1920×1080的编码宽高误当作拍摄横幅。

| 原编号 | 对应手机原片 | 原片相对微信时长差 | 关联证据 |
| --- | --- | ---: | --- |
{table}

6组仍使用同一source_family_id和C栋来源组，禁止原片进训练而微信版进验证/测试。原片成为后续标注优先来源，微信副本和原34候选保留作历史对照。

## 新增4段及用户确认

| 新编号 | 手机原文件 | 可见内容 | 时长 |
| --- | --- | --- | ---: |
{new_table}

用户确认均在同一C栋、同一轮补拍；教室编号C201。前批约16:30，补拍约17:30；手机文件名分别为17:00～17:10与17:48～17:51，近似口述与设备时间不一致，未假定时钟正确或进行同步标定。确切日期/高度/倾角的核实程度沿用元数据记录，不能由帧数推算真实距离。

本批保守按同C栋同日、相连走廊与C201的采集组整体作为训练/开发候选。标记不同房间和补拍轮次供后续分析，但不因画面变暗或开灯就把相近路线切到独立测试。正式验证/独立测试仍未建立；这不是声称同一栋不同房间永远不能划分，而是本轮不把相连同批数据当成独立泛化证据。

## 画质与标注取舍

- 真实暗走廊与C201内部已补到，后续不再重复要求用户拍相同弱光素材。V010补充开灯后的明暗变化。
- C201部分画面非常暗，只能标实际可见区域；不能按记忆填出桌椅、地面或通路。可用明亮参考协助理解场景，但黑暗中不可见的表面仍需ignore。
- 255是标注忽略值，不代表当前模型已具备可靠未知检测。弱光失效及不确定处理仍需独立检查。
- 当前教室材料主要是弱光扫描，明亮/开灯的C201或另一教室通道仍有补充价值；独立验证/测试需要另外保留未参与开发的完整场地或批次。
- 保留手机原始画幅和旋转信息，不拉伸、裁剪或增加亮度后冒充原始输入。后续模型输入与眼镜视场仍需确认。

## 候选已更新到手机原片

34张旧候选已按相近解码时间从原片重新选取，生成新的文件和编号；新增12张弱光、教室与开灯候选，共46张1080×1920 PNG。每张均记录原视频SHA256、实际解码时间、OpenCV报告帧位置、尺寸和PNG摘要；保存后回读像素一致。

原片与微信版帧率和帧数不同，没有直接复用旧帧号、像素坐标或标签。旧34张原片候选与微信版之间最大选取时间差约0.096秒，此处只是附近时间重选，不是逐帧同步。随机定位后的帧号是OpenCV报告位置，尚未核验为变帧率原片的真实顺序编号；事件时序评价另需验证。

46张均为无标签候选，独立采集场地数量没有因候选数量增加而变多。当前46张同组开发候选不等同于200～300张精标数据。已排出4张先标队列：走廊/栏杆、椅脚、台阶、C201弱光，见[标注队列](../../data/xiamen_capture_v1/annotation_candidates/campus_first_four_queue.json)。类别仍按pilot-v0.2；未生成语义标签、未训练。

## 技术检查

10原片ffprobe成功，全部解码到末尾，解码进度帧数合计{audit['summary']['decoded_frames_total']}；源文件尺寸与修改时间未变。{diagnosis_note}

手机与电脑10/10摘要一致的传输证据沿用[传输记录](../phone_import_20261101/transfer_manifest.json)。此次不连接手机或CM5，不启用摄像头/麦克风，不处理音轨，不改主方案。

## 结果入口

- [集中浏览页](review.html)：原片/微信对照、新4段关键画面、46张候选及原视频。
- [来源组登记](../../data/xiamen_capture_v1/phone_source_registry.json)、[46张候选清单](../../data/xiamen_capture_v1/annotation_candidates/phone_originals_v1_manifest.json)。
- [原片完整技术记录](technical_audit.json)、[技术检查说明](technical_audit.md)。
- 重建本报告：在工程独立环境运行`app/report_phone_sources_v1.py`。关联及候选生成脚本保留原件、拒绝覆盖已生成候选，不作为重复抽帧命令使用。
"""
    (OUT / "原片对应与补拍整理.md").write_text(text,encoding="utf-8")
    body=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>手机原片与补拍素材</title><style>body{font:16px system-ui;line-height:1.65;max-width:1150px;margin:24px auto;padding:0 16px;color:#243}img{max-width:100%;height:auto}video{max-width:100%;max-height:650px}section{margin:35px 0;border-top:1px solid #ddd;padding-top:15px}a{color:#165da3}.note{background:#eef5fa;padding:16px}</style>',
          '<h1>手机原片对应与补拍素材</h1><p class="note">6组原片与微信版本已关联，新4段为C栋/C201同轮补拍。当前共有46张1080×1920无标签候选，均为同一C栋开发组；未建立独立测试集、未训练。</p>',
          '<p><a href="原片对应与补拍整理.md">整理报告</a> · <a href="technical_audit.md">技术检查</a> · <a href="#new">新4段</a> · <a href="#frames">候选帧</a></p>']
    for pair in review['pairs']:
        body.append(f'<details><summary>{pair["old_id"]} · 微信/原片4处时间点对照</summary><img src="{pair["old_id"]}_version_comparison.jpg" alt="版本画面对照"></details>')
    body.append('<section id="new"><h2>新增弱光与教室片段</h2><p>用户确认同C栋同轮补拍，教室C201；不因光照变化随机划独立测试。</p>')
    for item in review['new_items']:
        url=os.path.relpath(ROOT/item['phone_path'],OUT).replace('\\','/')
        body.append(f'<h3>{item["id"]} · {html.escape(item["description"])}</h3><p>{item["duration_s"]:.1f}秒</p><img src="{item["id"]}_contact.jpg" alt="补拍质检预览"><details><summary>查看原视频（默认静音）</summary><video controls muted preload="none" src="{url}"></video></details>')
    body.append('</section><section id="frames"><h2>原片候选</h2><p>前34张从原片重新选取，新增12张；均无语义标签。暗处不猜不可见物体。</p><img src="original_candidates_contact.jpg" alt="34张原片候选"><img src="new_candidates_contact.jpg" alt="12张新增候选"></section></html>')
    (OUT/'review.html').write_text('\n'.join(body),encoding='utf-8')
    print(json.dumps({'confirmed_pairs':6,'new_grouped_clips':4,'original_candidates':len(frames),'labels':0,'report':str(OUT/'原片对应与补拍整理.md')},ensure_ascii=False))


if __name__ == '__main__':
    main()
