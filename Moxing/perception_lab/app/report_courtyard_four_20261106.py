"""只从已保存预测汇总四图新开发结果，突出逐图/尺度退化；不新增推理。"""

import json
import html
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eyeview_structure_batch_v1 import ROOT, save, sha

OUT=ROOT/"results/frozen_development_eval_v1/courtyard4_20261106"
ARMS={"native_B":"B：原生人物先验","native_D":"D：仅输出层适配","structure53":"53图低LR精修"}
PALETTE=np.array([(235,190,55),(170,60,65),(135,110,60),(240,100,35),(230,40,60),(45,160,210),
                  (245,60,160),(70,95,210),(80,155,70),(160,175,190),(165,65,220),(180,105,35),(25,115,55)],np.uint8)


def read(p):return json.loads(p.read_text(encoding="utf-8"))


def ratio(x):return "—" if x is None else f"{x:.2%}"


def main():
    result=read(OUT/"result.json");assert result["completed"] and result["real_image_forwards"]==12
    manifest=read(OUT/"manifest.json")
    metrics={a:read(OUT/a/"metrics.json") for a in ARMS}
    lines=["# 11月6日同场地新批次首4图开发比较", "",
      "用户已看过并批准4张局部标签，mask/几何未改。数据未加入训练，固定B/D/structure53、完整画面960、FP32，各4次推理，共12真实前向、3构造dummy。",
      "新开发整组接收、已知来源/图像/批次冲突与批准hash检查通过。独立场地/最终测试0，没有改阈值、选择best或替换默认模型。",
      "候选训练历史不同，本表只比较表现，不作某个单因素的因果归因。", "",
      "|候选|地面P/R|椅子P/R|纸箱P/R|台阶P/R|台阶误地面/GT|", "|---|---:|---:|---:|---:|---:|"]
    base_gt=None
    detail=[]
    for arm,label in ARMS.items():
        s=metrics[arm]["summary"];cm=np.asarray(s["confusion_matrix"])
        if base_gt is None:base_gt=cm.sum(1)
        assert np.array_equal(base_gt,cm.sum(1))
        vals=[s["classes"][c] for c in (0,10,11,3)]
        lines.append('|'+label+'|'+ '|'.join(f"{ratio(v['precision'])}/{ratio(v['recall'])}" for v in vals)+
                     f"|{s['stairs_to_ground']['numerator']}/{s['stairs_to_ground']['denominator']}|")
        for row in metrics[arm]["images"]:
            for c in (3,10,11):
                v=row["fine13"]["classes"][c]
                if v["GT"]:detail.append({**v,"candidate":arm,"id":row["id"],"class_id":c})
    lines += ["", "有效GT像素：地面283012、台阶856236、椅子9152、纸箱4390。仅本轮明确标注范围；灰255排除，不代表画面其他物体不存在。—表示对应分母为0，不是通过。",
       "", "|图|类别|GT像素|B召回|D召回|53图召回|", "|---|---|---:|---:|---:|---:|"]
    for sid in ("N06D01","N06D06","N06D07","N06D11"):
        for c in (3,10,11):
            rows=[next((r for r in detail if r["candidate"]==a and r["id"]==sid and r["class_id"]==c),None)for a in ARMS]
            if rows[0]:lines.append(f"|{sid}|{c}|{rows[0]['GT']}|"+'|'.join(ratio(r['recall'])for r in rows)+'|')
    lines += ["", "|候选|椅脚细类正确/GT|椅脚误地面/GT|椅脚误地面率|", "|---|---:|---:|---:|"]
    risks={}
    for a,label in ARMS.items():
        rows=[r for row in metrics[a]["images"] for r in row["risks"]["summary"] if r["group"]=="chair_support"]
        n=sum(r["GT"]for r in rows);tp=sum(r["fine_correct"]for r in rows);g=sum(r["as_walking_surface"]for r in rows)
        risks[a]={"GT":n,"fine_correct":tp,"as_walking_surface":g}
        lines.append(f"|{label}|{tp}/{n}|{g}/{n}|{g/n:.2%}|")
    latest_cm=np.asarray(metrics['structure53']['summary']['confusion_matrix'])
    paper_static=int(latest_cm[11,5]);paper_gt=int(latest_cm[11].sum())
    lines += ["", f"Astra复核区分命名与漏分：53图候选有{paper_static}/{paper_gt}（{paper_static/paper_gt:.2%}）纸箱GT像素被分为其他静态实体5；纸箱名称失败，不等于纸箱区域完全消失。",
       "判断：53图候选对本轮台阶优于B/D，但不能看98.13%汇总就宣称台阶可靠。近梯段GT832439、召回99.52%；入口梯段GT23797、召回49.60%，其中11986像素误地面。",
       "B、53图候选在两张新椅子与纸箱GT内均无正确细类；D只在D01椅子上有部分正确，D06椅子及两图纸箱仍0。",
       "命名错误与障碍误地面不同：53图候选有3570/4675椅脚像素误地面（76.36%），仍有严重缺陷。不能只凭近处训练/已标画面成绩宣布可部署。",
       "没有人物/路沿/车道GT，不报告这些类召回通过。两个椅子视角也不作为不同物体实例或独立场地计数。",
       "下一步优先利用已接收未标的较近椅子纸箱视角定位尺度/遮挡问题；不把本轮开发图回流训练或立即扩大网络。重要路线由Astra复核，默认研发入口不变。",
       "", "复现：.venv/Scripts/python.exe app/frozen_development_eval_v1.py --out results/frozen_development_eval_v1/courtyard4_20261106（已有结果目录拒绝覆盖，不需重跑）。本报告从缓存生成，无额外模型前向。"]
    (OUT/"四图开发比较.md").write_text('\n'.join(lines)+'\n',encoding="utf-8")
    save(OUT/"comparison.json",{"details":detail,"chair_support":risks,"same_GT_denominators":True,
       "structure53_paper_as_static":{"pixels":paper_static,"GT":paper_gt,"fraction":paper_static/paper_gt},
       "independent_test":0,"extra_model_forwards":0,"training_steps":0})
    cards=[];font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",19)
    crops={"N06D01":(640,235,785,435),"N06D06":(890,140,1015,290),"N06D07":(320,235,950,355),"N06D11":(100,0,1280,550)}
    for item in manifest["items"]:
        sid=item["id"];rgb=np.asarray(Image.open(ROOT/item["image"]).convert("RGB"));gt=np.asarray(Image.open(ROOT/item["mask"]))
        gtcolor=np.full(rgb.shape,145,np.uint8);valid=gt!=255;gtcolor[valid]=PALETTE[gt[valid]]
        images=[("原图",Image.fromarray(rgb)),("已审标签",Image.fromarray(gtcolor))]
        for arm,label in ARMS.items():
            pred=np.asarray(Image.open(OUT/arm/(sid+'.png')))
            cm=np.bincount(13*gt[valid].astype(np.int64)+pred[valid],minlength=169).reshape(13,13)
            old=next(r for r in metrics[arm]["images"] if r['id']==sid)
            assert np.array_equal(cm,np.asarray(old['fine13']['confusion_matrix']))
            images.append((label,Image.fromarray((rgb*.45+PALETTE[pred]*.55).astype(np.uint8))))
        box=crops[sid];canvas=Image.new("RGB",(2000,460),'#f1f4f8');draw=ImageDraw.Draw(canvas)
        for col,(label,img) in enumerate(images):
            draw.text((col*400+8,8),label,font=font,fill='#172033')
            crop=img.crop(box);crop.thumbnail((390,400))
            # 小目标显示放大，保留像素边界。
            if crop.width<300 and crop.height<300:
                scale=min(390/crop.width,400/crop.height);crop=crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.NEAREST)
            canvas.paste(crop,(col*400+5,45))
        canvas.save(OUT/(sid+'_comparison.png'))
        cards.append(f'<section><h2>{sid}</h2><p>同一图、同一已审标签；黄地面、橙台阶、蓝静态实体、紫椅子、赭纸箱。灰255未标。</p><img src="{sid}_comparison.png"></section>')
    (OUT/"review.html").write_text('<!doctype html><meta charset="utf-8"><title>四图新开发结果</title>'
        '<style>body{font:17px/1.6 system-ui;max-width:1700px;margin:24px auto;background:#f2f5f8;color:#172033}section{background:white;padding:20px;margin:20px 0}img{max-width:100%}</style>'
        '<h1>新开发四图：台阶局部改善，较远椅子纸箱仍失败</h1><p>本页为已审后实际模型输出，无须重新批准旧标签。'
        '同场地新批次，未加入训练；12真实前向，无有效深度或通行结论。</p>'
        '<p>53图候选入口台阶仅49.60%召回，近梯段99.52%，不能由98.13%汇总掩盖差异；三候选纸箱细类均0正确，但53图候选98.86%纸箱GT被分为静态实体，并非全部消失。</p>'
        '<p><a href="四图开发比较.md">详细分母、收益与退化</a></p>'+''.join(cards),encoding="utf-8")
    save(OUT/"report_checks.json",{"same_GT_denominators":True,"cached_PNG_confusions_recounted":12,
         "extra_model_forwards":0,"training_steps":0,"manifest_sha256":sha(OUT/"manifest.json")})
    print({"cached_predictions_recounted":12,"new_model_forwards":0,"report_ready":True})


if __name__=="__main__":main()
