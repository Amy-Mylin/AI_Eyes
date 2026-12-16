"""仅修用户指出的D02地面边界与D07漏标踏石；保留v2，v3待真人复核。"""

import copy
import json
import re
import numpy as np
from PIL import Image
from eyeview_structure_batch_v1 import ROOT,polygon,render,save,sha
from semantic13_smoke_v1 import pair


def main():
    data=ROOT/'data/annotation_boundary_r3_20261107';out=ROOT/'results/annotation_boundary_r3_20261107'
    if data.exists():
        for p in data.glob('*_r3.json'):
            assert json.loads(p.read_text(encoding='utf-8'))['human_review']['status']=='pending'
    data.mkdir(exist_ok=True);out.mkdir(exist_ok=True)
    cards=[];checks=[]
    for ident in ('N06D02','N06D07'):
        oldpath=ROOT/'data/annotation_coverage_revision_v2'/(ident+'_review_v2.json')
        a=json.loads(oldpath.read_text(encoding='utf-8'));assert a['human_review']['status']=='pending'
        original=Image.open(ROOT/a['image']).convert('RGB');oldmask=np.asarray(Image.open(ROOT/a['mask']))
        regions=copy.deepcopy(a['regions'])
        if ident=='N06D02':
            target=next(r for r in regions if r['id']=='left_curve_paving')
            inner=target['points'][target['points'].index([1279,226]):]
            assert inner[0]==[1279,226]
            # 对照原图含鹅卵石外缘逐点重描，不能用横跨草地的长直线拟合弯道。
            outer=[[330,719],[340,700],[352,675],[365,650],[378,625],[391,600],[405,575],[418,550],
                   [431,525],[444,500],[458,475],[470,450],[483,425],[496,400],[515,375],[537,350],
                   [565,325],[603,300],[650,275],[725,250],[820,237],[916,229],[1000,225],[1090,224],
                   [1190,221],[1279,214]]
            target['points']=outer+inner
            target['description_zh']='按原图逐点修正草土/鹅卵石/铺装可见边界；前景漏掉的铺装补回0，远端吞入的自然地面改回2'
            notes=['前景原边界漏掉部分鹅卵石铺装，现补入0','中段与远端原折线吞入部分草土，现按可见边界重描','草土2与硬铺装0的语义边界，不凭此新标路沿4或编造落差']
            box=(300,185,1050,720)
        else:
            regions.append(polygon('right_last_visible_paver_r3',0,[[801,405],[819,404],[832,406],[852,413],[849,416],[801,417]]))
            notes=['补右侧最后一块可见踏石，归硬铺装0','保留踏石周围及间隙的自然地面2，不把整块外接框涂成铺装','本次不改变入口台阶3、人物局部或其他类别']
            box=(730,360,880,435)
        annotation={**a,'regions':regions,'mask':str((data/(ident+'_r3.png')).relative_to(ROOT)),
            'human_review':{'status':'pending','source':None,'reason':'用户指出v2边界/漏标，需要修订后确认'},
            'is_human_ground_truth':False,'training_allowed':False,'coverage_status':'boundary_r3_pending_user_review',
            'revision_parent':{'annotation':str(oldpath.relative_to(ROOT)),'sha256':sha(oldpath),'mask_sha256':sha(ROOT/a['mask'])},
            'boundary_revision_notes':notes}
        save(data/(ident+'_r3.json'),annotation);mask=render(regions,original.size);Image.fromarray(mask).save(ROOT/annotation['mask'])
        changed=mask!=oldmask
        assert set(np.unique(oldmask[changed])).issubset({0,2}) and set(np.unique(mask[changed])).issubset({0,2})
        assert all(np.array_equal(mask==c,oldmask==c)for c in range(13)if c not in (0,2))
        assert np.array_equal(mask==255,oldmask==255)
        colors={0:(235,190,55),2:(135,110,60),3:(240,100,35),5:(45,160,210),6:(240,60,160),8:(90,170,65),10:(165,65,220),11:(180,105,35),12:(20,105,50)}
        previews=[]
        for version,arr in [('v2',oldmask),('r3',mask)]:
            col=np.full((*mask.shape,3),145,np.uint8)
            for c,rgb in colors.items():col[arr==c]=rgb
            rgb=np.asarray(original).copy();valid=arr!=255;rgb[valid]=(rgb[valid]*.55+col[valid]*.45).astype(np.uint8)
            img=Image.fromarray(rgb);img.save(out/(ident+'_'+version+'_overlay.png'));previews.append(img)
        w,h=box[2]-box[0],box[3]-box[1];strip=Image.new('RGB',(w*3,h))
        for n,img in enumerate([original]+previews):strip.paste(img.crop(box),(n*w,0))
        if ident=='N06D07':strip=strip.resize((w*9,h*3),Image.Resampling.NEAREST)
        strip.save(out/(ident+'_source_v2_r3_detail.png'))
        diff=np.asarray(original).copy();diff[changed]=(diff[changed]*.3+np.array([255,40,40])*.7).astype(np.uint8)
        Image.fromarray(diff).save(out/(ident+'_changed_pixels.png'))
        _,target,tx=pair({'image':a['image'],'mask':annotation['mask']});Image.fromarray(target).save(out/(ident+'_960_mask.png'))
        assert np.array_equal(mask,np.asarray(Image.open(ROOT/annotation['mask'])))
        item={'id':ident,'image':a['image'],'mask':annotation['mask'],'annotation':str((data/(ident+'_r3.json')).relative_to(ROOT)),
              'binding':{k:sha(ROOT/p)for k,p in [('image',a['image']),('mask',annotation['mask']),('annotation',str((data/(ident+'_r3.json')).relative_to(ROOT)))]}}
        save(data/(ident+'_binding.json'),item)
        checks.append({'id':ident,'changed_pixels':int(changed.sum()),'paving_to_natural':int(((oldmask==0)&(mask==2)).sum()),
           'natural_to_paving':int(((oldmask==2)&(mask==0)).sum()),'only_classes_0_2_changed':True,'ignore_unchanged':True,
           'old_version_untouched':sha(oldpath)==annotation['revision_parent']['sha256'],
           'mask_mode':'L','coordinate_repaint_exact':np.array_equal(mask,render(regions,original.size)),
           'transform':tx,'human_approved':False})
        cards.append(f'<section><h2>{ident}</h2><ul>'+''.join('<li>'+s+'</li>'for s in notes)+f'</ul><p>以下从左到右：原图／上版v2／本版r3。</p><img src="{ident}_source_v2_r3_detail.png">'
          f'<details><summary>本版全图</summary><img src="{ident}_r3_overlay.png"></details><details><summary>仅改动像素（红色）</summary><img src="{ident}_changed_pixels.png"></details>'
          f'<p><a href="../../{item["annotation"]}">可编辑JSON</a> · <a href="../../{annotation["mask"]}">单通道掩膜</a></p></section>')
    save(out/'technical_checks.json',{'items':checks,'new_model_forwards':0,'training_steps':0,'remaining_four_not_approved':True})
    (out/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>两处边界修订r3</title>'
      '<style>body{font:17px/1.6 system-ui;max-width:1500px;margin:24px auto;background:#f2f5f8;color:#172033}section{background:white;padding:20px;margin:20px 0}img{max-width:100%}</style>'
      '<h1>只修用户指出的N06D02、N06D07：r3待复核</h1><p>只改变自然地面2与硬铺装0的可见边界；没有更换模型或给出通行结论。T01、N06D01已批v2不改；N06D06、N06D11本次不改、仍未批准。</p>'+''.join(cards),encoding='utf-8')
    refs=re.findall(r'(?:href|src)="([^"]+)"',(out/'review.html').read_text(encoding='utf-8'));assert all((out/r).resolve().is_file()for r in refs)
    print({'changed':checks,'links_passed':len(refs),'new_forwards':0})


if __name__=='__main__':main()
