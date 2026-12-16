"""复用远景与新近景缓存，报告尺度相关改善和仍失败项；不新增前向。"""

import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from report_courtyard_four_20261106 import ROOT,ARMS,PALETTE,ratio
from eyeview_structure_batch_v1 import save,sha


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    out=ROOT/'results/frozen_development_eval_v1/near1_20261106'
    far=ROOT/'results/frozen_development_eval_v1/courtyard4_20261106'
    result=read(out/'result.json');assert result['completed'] and result['real_image_forwards']==3
    manifest=read(out/'manifest.json');near_item=manifest['items'][0]
    far_item=next(r for r in read(far/'manifest.json')['items'] if r['id']=='N06D01')
    rows=[];lines=['# 同原片较近一图开发尺度对照','',
      'N06D01为N06V01约14s，N06D02约20s；后者经用户明确看过并批准，仅作开发、不训练。',
      '固定B/D/structure53、960完整画面、FP32。原远景缓存复用；近景新增3真实前向、3必要构造dummy。没有调阈值/选择best/更新权重。',
      '纸箱在网络输入中的标注外框约47×48→123×144像素；椅子约83×132→214×281。但近景椅脚端被画面裁切，姿态、透视和可见范围同时变化，不能称严格单因素尺度实验，也不换算真实距离。','',
      '|候选|远椅子P/R|近椅子P/R|远纸箱P/R|近纸箱P/R|','|---|---:|---:|---:|---:|']
    for a,label in ARMS.items():
        f=next(r for r in read(far/a/'metrics.json')['images'] if r['id']=='N06D01')
        n=read(out/a/'metrics.json')['images'][0]
        for item,row,path in ((far_item,f,far),(near_item,n,out)):
            pred=np.asarray(Image.open(path/a/(item['id']+'.png')));gt=np.asarray(Image.open(ROOT/item['mask']));valid=gt!=255
            cm=np.bincount(13*gt[valid].astype(np.int64)+pred[valid],minlength=169).reshape(13,13)
            assert np.array_equal(cm,np.asarray(row['fine13']['confusion_matrix']))
        fc=f['fine13']['classes'];nc=n['fine13']['classes']
        vals=[fc[10],nc[10],fc[11],nc[11]]
        lines.append('|'+label+'|'+'|'.join(f"{ratio(x['precision'])}/{ratio(x['recall'])}"for x in vals)+'|')
        rows.append({'candidate':a,'far':f,'near':n})
    lines+=['','远景椅子/纸箱GT5752/2963像素；近景GT33581/25060像素。以上只在各自局部有效标签内评分，P不是整图所有未标区域的误报率。',
            '', '|候选|远景椅脚误地面/GT|近景可见椅脚误地面/GT|近纸箱误静态实体5/GT|','|---|---:|---:|---:|']
    for row in rows:
        f=row['far']['risks']['summary'][0];n=row['near']['risks']['summary'][0]
        cm=np.asarray(row['near']['fine13']['confusion_matrix']);g=int(cm[11].sum());s=int(cm[11,5])
        lines.append(f"|{ARMS[row['candidate']]}|{f['as_walking_surface']}/{f['GT']} ({f['as_walking_surface']/f['GT']:.2%})|"
                     f"{n['as_walking_surface']}/{n['GT']} ({n['as_walking_surface']/n['GT']:.2%})|{s}/{g} ({s/g:.2%})|")
    lines+=['','判断：近景椅子召回B20.12%、D69.57%、53图42.35%，均比本配对远景提高；D纸箱召回29.64%，B/53图仍0。',
       '53图候选近景纸箱23987/25060（95.72%）仍误成静态实体5，细类命名问题不只在很小目标上存在。',
       'D近景可见椅脚误地面15.10%，53图59.03%，均仍有实体漏分；近远GT范围不同，不能声称相同椅脚端点的纯尺度提升。',
       'D在本近景优于53图，并不使它成为整体默认；之前台阶/远景纸箱和椅脚缺陷仍保留，未评人物、路沿、新场地、目标板或通行。',
       '下一项先盘点已有获准训练来源的尺度、场景和负例覆盖，找互补监督是否已存在。保留本11月6日整组开发用途，不继续堆同框中间帧，也不立即扩大网络。','',
       '批准记录：results/development_near_scale_20261106/human_review_N06D02_20261106.json。新运行：app/frozen_development_eval_v1.py --manifest data/development_near_scale_20261106/manifest.json --out results/frozen_development_eval_v1/near1_20261106。已有结果不重跑；本报告复用6份缓存，不新增模型前向。']
    (out/'近远尺度对照.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(out/'paired_comparison.json',{'rows':rows,'cached_PNG_recounted':6,'extra_forwards':0,'training_steps':0,
        'same_source_video':near_item['source']['sha256']==far_item['source']['sha256'],
        'strict_single_factor':False,'independent_test':0})
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19);cards=[]
    for item,folder,box,title in ((far_item,far,(640,235,785,435),'已审远景，缓存复用'),(near_item,out,(610,340,930,720),'新批准近景，仅新增3前向')):
        rgb=np.asarray(Image.open(ROOT/item['image']).convert('RGB'));gt=np.asarray(Image.open(ROOT/item['mask']));color=np.full(rgb.shape,145,np.uint8);valid=gt!=255;color[valid]=PALETTE[gt[valid]]
        imgs=[('原图',Image.fromarray(rgb)),('已审标签',Image.fromarray(color))]
        for a,label in ARMS.items():
            pred=np.asarray(Image.open(folder/a/(item['id']+'.png')))
            imgs.append((label,Image.fromarray((rgb*.45+PALETTE[pred]*.55).astype(np.uint8))))
        canvas=Image.new('RGB',(2000,510),'#f2f5f8');d=ImageDraw.Draw(canvas)
        for i,(label,img) in enumerate(imgs):
            d.text((400*i+8,8),label,font=font,fill='#172033');img=img.crop(box)
            scale=min(390/img.width,450/img.height);img=img.resize((round(img.width*scale),round(img.height*scale)),Image.Resampling.NEAREST)
            canvas.paste(img,(i*400+5,45))
        filename=item['id']+'_scale_comparison.png';canvas.save(out/filename)
        cards.append(f'<section><h2>{title}</h2><img src="{filename}"></section>')
    (out/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>近远尺度开发对照</title>'
      '<style>body{font:17px/1.6 system-ui;max-width:1700px;margin:24px auto;background:#f2f5f8;color:#172033}section{background:white;padding:20px;margin:20px 0}img{max-width:100%}</style>'
      '<h1>近景有改善，但纸箱命名和椅脚仍未解决</h1><p>同原片两时刻；仅近景新增3前向，无训练。放大对比用于看错误，不表示相同真实距离或相同目标范围。</p>'
      '<p>紫椅子、赭纸箱、蓝静态实体、黄地面；灰标签为未标。D只在此近景更好，不自动替换默认模型；本页不是新标签审批。</p>'
      '<p><a href="近远尺度对照.md">分母、改善与限制</a></p>'+''.join(cards),encoding='utf-8')
    print({'cached_predictions_recounted':6,'extra_forwards':0,'report_ready':True})


if __name__=='__main__':main()
