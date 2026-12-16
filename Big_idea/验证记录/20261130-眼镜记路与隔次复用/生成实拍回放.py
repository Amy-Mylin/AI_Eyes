"""把两次独立文件的左红外实拍和离线判读结果装入无外网依赖的回放页面。"""
import argparse
import base64
import csv
import json
from pathlib import Path
import cv2


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def snapshot(path):
    image=cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:raise FileNotFoundError(path)
    image=cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA)
    ok,jpeg=cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,77])
    assert ok
    return "data:image/jpeg;base64,"+base64.b64encode(jpeg).decode("ascii")


def build(root,out):
    source=root/"联网链路测试/数据/20261128_111411_029fbccc_运动复验"
    teacher=source/"A_c5570f5f/raw"
    query=source/"B_7be29ec9/raw"
    session=out/"双向参考_rootsift"
    scoring=read_csv(session/"标线复认逐帧.csv")
    pairwise=read_csv(session/"标线帧对证据.csv")
    cues=read_csv(out/"提前预告逐帧.csv")
    assert len(scoring)==len(cues)==66
    refinfo=json.loads((session/"标线复认对照.json").read_bytes())["references"]
    edgeinfo=json.loads((out/"提前预告对照.json").read_bytes())["additional_refs"]
    refpairs={float(a.get("side_s",a.get("sec"))):a["pair"] for a in refinfo+edgeinfo}
    frames_a=read_csv(teacher/"cam0.csv");frames_b=read_csv(query/"cam0.csv")
    images={};rows=[]
    for a,c in zip(scoring,cues):
        sec=float(a["side_s"]);assert sec==float(c["sec"])
        index=int(a["query_pair"])
        key="b"+str(index);images[key]=snapshot(query/"cam0"/frames_b[index]["file"])
        ref=None;name=""
        if a["near_check"]:
            selected=[r for r in pairwise if r["query_pair"]==a["query_pair"] and r["anchor"]==a["near_check"]
                      and r["reason"]=="ok" and float(r["translation_m"])<=.75]
            if selected:
                ref=float(max(selected,key=lambda r:int(r["inliers"]))["ref_side_s"])
                name="地点 "+a["near_check"]
        elif c["edge_observation"] and c["edge_observation"]==c["expected"] and c["edge_ref_side_s"]:
            ref=float(c["edge_ref_side_s"])
            name=c["edge_observation"][0]+" → "+c["edge_observation"][1]+" 途中"
        rkey=None
        if ref is not None:
            i=refpairs[ref];rkey="a"+str(i)
            if rkey not in images:images[rkey]=snapshot(teacher/"cam0"/frames_a[i]["file"])
        rows.append(dict(t=sec, query=key,ref=rkey,ref_label=name,stamp_ref=ref,anchor=a["twice"],
                         single_anchor=a["near_check"],edge=c["edge_observation"],expected=c["expected"],
                         event=c["event"],foot=[float(a["x_m"]),float(a["y_m"])] if a["usable_side"]=="1" else None))
    payload=json.dumps(dict(rows=rows,images=images),ensure_ascii=False,separators=(",",":"))
    page="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>眼镜记路与复走回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f0;color:#18392f;font:15px/1.55 "Microsoft YaHei",system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:24px clamp(12px,3vw,34px)}h1{font-size:clamp(24px,3.4vw,38px);line-height:1.15;margin:0}header p{margin:7px 0 16px;color:#4e655a}
.panel{background:#fff;border:1px solid #c8d4c9;border-radius:11px;padding:14px}.toolbar,.jump,.line,.meta{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.toolbar{justify-content:space-between}select,button{font:inherit;cursor:pointer;padding:5px 10px;border:1px solid #a8bbae;background:#f6f8f3;color:#204534;border-radius:5px}.line{flex-wrap:nowrap;margin:8px 0}.line input{flex:1;min-width:40px;accent-color:#267350}.line output{font-variant-numeric:tabular-nums;min-width:70px}#play{min-width:65px}.jump button{font-size:12px}.images{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:14px 0 10px}figure{margin:0;min-width:0;background:#28342d;border-radius:8px;overflow:hidden}figcaption{padding:5px 10px;font-size:13px;color:#fff;background:#2e4438}.frame{position:relative;width:100%;aspect-ratio:4/3;display:grid;place-items:center;color:#d6ded9;text-align:center}.frame img{width:100%;height:100%;display:block;object-fit:contain}.frame [hidden],.frame img[hidden]{display:none!important}.result{border-left:4px solid #2d745a;padding:5px 13px;background:#eaf2eb}.result h2{margin:0;font-size:20px}.result p{margin:3px 0}.meta,footer{color:#52665b;font-size:13px;margin-top:6px}.info{margin:16px 0 4px;font-size:15px}footer a{color:#2b5e47}.meta span+span:before{content:"·";margin-right:8px}@media(max-width:650px){main{padding-top:14px}.panel{padding:10px}.images{gap:5px}.images figcaption{font-size:11px;padding:4px 5px}.jump{gap:4px}.jump button{padding:4px 6px}.frame{font-size:11px}.toolbar label{font-size:12px}}
</style></head><body><main><header><h1>眼镜记路与复走回放</h1><p>两次 D435i 标线采集。A、B、C 是三个地面标记，左右两张图均取自真实左红外帧。</p></header>
<div class="panel"><div class="toolbar"><label>回放情境 <select id="mode"><option value="normal">原始复认结果</option><option value="drop">实验注入：漏掉第一次 B</option></select></label><span>本次核对顺序　C → B → A → B</span></div>
<div class="line"><button id="play">播放</button><input id="scrub" type="range" min="0" max="65" value="19" aria-label="选择查询帧"><output id="clock"></output></div>
<div class="jump" id="jumps"></div><div class="images"><figure><figcaption>第二次录制 · 当前画面</figcaption><div class="frame"><img id="query" alt="第二次录制实际画面"></div></figure><figure><figcaption id="ref-title">第一次录制 · 对照画面</figcaption><div class="frame"><img id="ref" alt="第一次录制的地标参考"><span id="empty" hidden>本帧没有合格参考</span></div></figure></div>
<div class="result" aria-live="polite"><h2 id="decision"></h2><p id="reason"></p></div><div class="meta"><span id="progress"></span><span id="side"></span></div></div>
<p class="info">第一批走过往返路段，提供地点和接近时的参考。第二批重启查询程序，按每 0.5 秒一帧复核。侧拍脚位仅用于评分。画面显示路线候选状态，头部转向、前方通路与实际出声仍需单独验证。</p>
<footer><a href="推演结论.md">查看方法、数据口径和实机待验项</a></footer></main><script id="data" type="application/json">__PAYLOAD__</script><script>
const {rows,images}=JSON.parse(document.querySelector('#data').textContent);
const el=id=>document.getElementById(id);let timer=null;
const labels=[[1,'起点 C'],[19,'第一次预告'],[27,'第一次认到 B'],[34,'回 A 前预告'],[47,'认到 A'],[52,'最后一次预告'],[65,'终点 B']];
for(const [i,text] of labels){const b=document.createElement('button');b.textContent=text;b.onclick=()=>{stop();el('scrub').value=i;render()};el('jumps').append(b)}
function stop(){if(timer)clearInterval(timer);timer=null;el('play').textContent='播放'}
function render(){
 const i=+el('scrub').value,r=rows[i],drop=el('mode').value==='drop',muted=drop&&r.t>=11&&r.t<=17;
 let step=-1,conflict=false,action='',preview='',order='CBAB';
 for(let j=0;j<=i;j++){
  const v=rows[j],silenced=drop&&v.t>=11&&v.t<=17,c=silenced?'':v.anchor;
  action='';if(conflict)continue;
  if(step<3&&c&&c===order[step+1]){step++;action='arrived';preview='';}
  else if(step>=0&&c&&c!==order[step]){conflict=true;}
  else if(!silenced&&v.event==='preview_next_checkpoint'&&step>=0&&step<3&&v.edge===order.slice(step,step+2)){preview=v.edge;action='preview'}
 }
 el('clock').textContent=r.t.toFixed(1)+' / 32.5 秒';el('query').src=images[r.query];
 const showRef=r.ref&&!muted;el('ref').hidden=!showRef;el('empty').hidden=!!showRef;
 if(showRef)el('ref').src=images[r.ref];else el('ref').removeAttribute('src');
 el('ref-title').textContent='第一次录制 · '+(showRef?r.ref_label+'，'+r.stamp_ref+' 秒':'对照画面');
 el('empty').textContent=muted?'故障注入已屏蔽本帧识别':'本帧没有合格参考';
 el('progress').textContent='已确认的经过顺序：'+(step<0?'等待起点':order.slice(0,step+1).split('').join(' → '));
 el('side').textContent=r.foot?'侧拍脚位：('+r.foot[0].toFixed(2)+', '+r.foot[1].toFixed(2)+') 米':'侧拍脚位未计分';
 let title='等待更多位置证据',why='暂不推进路段。';
 if(conflict){title='暂停并重新确认位置、方向';why='首次 B 被漏掉后看到了 A，不能把最后一次 B 当成第一次经过。';}
 else if(step===3){title='已认到终点标记 B';why='这段回放完成了地点顺序核对；真实教室到达还要核对楼层和门牌。';}
 else if(action==='arrived'){title='已认到标记 '+order[step];why='连续两帧的近点几何核对相符。';}
 else if(action==='preview'){title='可提前预告：正接近 '+preview[1];why='当前帧与前一帧均认到这条路的接近视角。此时仍需继续核对实际转向点。';}
 else if(muted){title='实验注入：暂时没有地点证据';why='11 至 17 秒故意屏蔽识别，真实相机画面仍可查看。';}
 else if(r.anchor){title='仍可认到标记 '+r.anchor;why='同一处重复出现不增加进度。';}
 else if(r.single_anchor){title='单帧候选：标记 '+r.single_anchor;why='尚在等待连续证据。';}
 else if(preview){title='已预告，等待确认 '+preview[1];why='只有预告不能确认已经到达。';}
 el('decision').textContent=title;el('reason').textContent=why;
}
el('play').onclick=()=>{if(timer){stop();return}if(+el('scrub').value===65)el('scrub').value=0;el('play').textContent='暂停';render();timer=setInterval(()=>{let i=+el('scrub').value;if(i===65){stop();return}el('scrub').value=++i;render();if(i===65)stop()},500)};
el('scrub').oninput=()=>{stop();render()};el('mode').onchange=()=>{stop();render()};render();
</script></body></html>"""
    (out/"打开实拍回放.html").write_text(page.replace("__PAYLOAD__",payload),encoding="utf8")
    print("查询帧",len(rows),"不重复嵌入图",len(images),"页面字节",(out/"打开实拍回放.html").stat().st_size)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();build(a.root,a.out)

