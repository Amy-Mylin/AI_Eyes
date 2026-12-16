"""用已保存的同源Z16和事件记录复查左右视野，输出静音回看。"""

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from side_space import inspect_side_space, read_depth_png


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_spec(source, row, png, scope):
    identity = f"{row['session']}:{row['sourceEpoch']}"
    intrinsics = dict(source['depthIntrinsics'])
    intrinsics['recorded_source'] = intrinsics['source']
    intrinsics['source'] = identity
    return {
        'schema': 'side-space-input.v1',
        'depth': {
            'png': str(png.resolve()), 'source': identity,
            'session': row['session'], 'epoch': row['sourceEpoch'],
            'frame_id': row['seq'], 'scale_m': source['depthScaleM'],
            'min_depth_m': 0.3, 'max_depth_m': 8.0, 'clock_domain': 'offline_replay',
        },
        'intrinsics': intrinsics,
        'scope': {
            'source': identity, 'plane_z_m': scope['plane_z_m'],
            'row_start': scope['row_start'], 'row_end': scope['row_end'] - 1,
            'inner_lateral_m': scope['inner_m'],
            'outer_lateral_m': scope['outer_m'],
        },
        'clock': {
            'domain': 'offline_replay', 'explicit': True,
            'observed_at_s': row['observedNs'] / 1e9,
            'evaluation_at_s': row['emittedNs'] / 1e9,
            'valid_until_s': row['validUntilNs'] / 1e9,
        },
    }


def preview(raw, scale):
    mm = np.clip(raw.astype(float) * scale * 1000, 0, 8000)
    colored = cv2.applyColorMap((255 * mm / 8000).astype('uint8'), cv2.COLORMAP_TURBO)
    colored[(raw == 0) | (raw == 65535) | (mm < 300)
            | (raw.astype(float) * scale > 8)] = 0
    ok, encoded = cv2.imencode('.jpg', colored)
    if not ok:
        raise ValueError('深度预览编码失败')
    return base64.b64encode(encoded).decode('ascii')


def write_view(out, cases, summary):
    data = json.dumps({'cases': cases, 'summary': summary}, ensure_ascii=False).replace('<', '\\u003c')
    template = '''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>左右可见空间复查</title>
<style>
body{margin:0;background:#101b20;color:#eef5f6;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1180px;margin:auto;padding:24px}h1{font-size:30px;margin:0 0 8px}p{margin:8px 0;color:#c4d3d5}
select{background:#203840;color:#fff;border:1px solid #8ca9b0;padding:10px;font:inherit;width:min(100%,560px)}
.views{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0}figure{margin:0;background:#172930;padding:12px}
.pane{position:relative}img{display:block;width:100%;aspect-ratio:4/3;object-fit:contain}svg{position:absolute;inset:0;width:100%;height:100%}
figcaption{padding-top:8px}table{border-collapse:collapse;width:100%;background:#172930}th,td{text-align:left;padding:10px;border-bottom:1px solid #36515b}
.decision{padding:14px;border-left:4px solid #9be0ce;background:#203840;font-size:20px}.legend{font-size:14px}details{margin-top:18px}pre{white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:760px){.views{grid-template-columns:1fr}main{padding:14px}h1{font-size:25px}}
</style>
<main><h1>左右可见空间复查</h1><p>已录场景 · 原始深度计算 · 静音查看</p>
<label for="case">选择场景与观察带 </label><select id="case"></select>
<div class="views"><figure><img id="rgb" alt="原记录彩色画面"><figcaption>原记录彩色画面</figcaption></figure>
<figure><div class="pane"><img id="depth" alt="原生深度可视化"><svg id="overlay" viewBox="0 0 640 480" aria-label="检查范围和连续已观察区段"></svg></div>
<figcaption id="scope"></figcaption><p class="legend">虚线框表示检查范围，绿色线表示连续有效远回波。黑色区域缺少有效深度。</p></figure></div>
<p class="decision" id="decision"></p><p>这里比较指定观察带。地面、完整身体高度和绕行连接仍待验证。</p>
<table><thead><tr><th>镜头方向</th><th>已测射线跨度</th><th>缺测也算空时的上界</th><th>未看清比例</th></tr></thead><tbody id="metrics"></tbody></table>
<p id="holdout"></p><details><summary>来源与复核范围</summary><pre id="source"></pre></details>
</main><script id="data" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent);
const select=document.getElementById('case');
data.cases.forEach((c,i)=>{const o=document.createElement('option');o.value=i;o.textContent=c.label;select.append(o);});
function render(){
  const c=data.cases[Number(select.value)],r=c.result,s=r.scope;
  document.getElementById('rgb').src='data:image/jpeg;base64,'+c.rgb;
  document.getElementById('depth').src='data:image/jpeg;base64,'+c.depth;
  document.getElementById('scope').textContent=`光轴前方 ${s.plane_z_m} 米 · 深度图第 ${s.row_start}–${s.row_end} 行 · 原帧 ${r.frame_id}`;
  document.getElementById('decision').textContent=r.comparison;
  const svg=document.getElementById('overlay');svg.replaceChildren();
  const tbody=document.getElementById('metrics');tbody.replaceChildren();
  for(const [key,name] of [['left','左侧'],['right','右侧']]){
    const side=r[key];if(!side)continue;
    const rect=document.createElementNS('http://www.w3.org/2000/svg','rect');
    const [a,b]=side.candidate_pixels;
    for(const [k,v] of Object.entries({x:a,y:s.row_start-3,width:b-a+1,height:s.row_end-s.row_start+7,fill:'none',stroke:'#f5d87d','stroke-width':1.5,'stroke-dasharray':'5 3'}))rect.setAttribute(k,String(v));
    svg.append(rect);
    if(side.lower_bound.pixels){const line=document.createElementNS('http://www.w3.org/2000/svg','line');const [x1,x2]=side.lower_bound.pixels;
      for(const [k,v] of Object.entries({x1,x2,y1:(s.row_start+s.row_end)/2,y2:(s.row_start+s.row_end)/2,stroke:'#77ffee','stroke-width':4}))line.setAttribute(k,String(v));svg.append(line);}
    const tr=document.createElement('tr');
    [name,(side.lower_bound.width_m*100).toFixed(1)+' 厘米',(side.upper_bound.width_m*100).toFixed(1)+' 厘米',(side.unknown_fraction*100).toFixed(1)+'%'].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td);});tbody.append(tr);
  }
  document.getElementById('source').textContent=JSON.stringify({session:r.session,epoch:r.epoch,frame:r.frame_id,result:r.status,scope:r.scope,depth_sha256:c.depth_sha256,validation:data.summary},null,2);
}
select.addEventListener('change',render);render();
const counts=data.summary.holdout_direction_counts;
document.getElementById('holdout').textContent=`锁定参数后，另查 ${data.summary.holdout_frames} 帧已有记录。右宽 ${counts.right||0} 帧，左宽 ${counts.left||0} 帧，暂无法比较 ${counts.inconclusive||0} 帧。`;
</script></html>'''
    (out / '查看结果.html').write_text(template.replace('__DATA__', data), encoding='utf-8')


def run(events, images, scope_file, out):
    scope = json.loads(scope_file.read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in events.read_text(encoding='utf-8-sig').splitlines() if line]
    relevant = [row for row in rows if row['kind'] in ('source', 'observation')]
    if len({row['session'] for row in relevant}) != 1:
        raise ValueError('原始来源和观测必须属于同一会话')
    observation_rows = [row for row in relevant if row['kind'] == 'observation']
    source_rows = [row for row in relevant if row['kind'] == 'source']
    if len({row['seq'] for row in observation_rows}) != len(observation_rows):
        raise ValueError('观测序号重复')
    if len({row['sourceEpoch'] for row in source_rows}) != len(source_rows):
        raise ValueError('来源epoch重复')
    observations = {row['seq']: row for row in rows if row['kind'] == 'observation'}
    sources = {row['sourceEpoch']: row for row in rows if row['kind'] == 'source'}
    if any(row['sourceEpoch'] not in sources for row in observation_rows):
        raise ValueError('观测缺少同轮来源')
    sessions = {row['session'] for row in observations.values()}
    if len(sessions) != 1:
        raise ValueError('仅接受同一次原始会话')
    out.mkdir(parents=True, exist_ok=False)
    results = []
    cases = []
    case_specs = [(242, '放箱前', scope), (1986, '中央有箱', scope),
                  (3425, '移箱后', scope),
                  (1986, '同帧换观察带，缺测反例', dict(scope, row_start=270, row_end=275))]
    for seq, label, selected in case_specs:
        row = observations[seq]
        source = sources[row['sourceEpoch']]
        png = images / f'{seq:06d}.png'
        raw = read_depth_png(png)
        spec = build_spec(source, row, png, selected)
        result = inspect_side_space(spec, raw)
        results.append({'label': label, 'depth_sha256': sha256(png), 'input': spec, 'result': result})
        rgb = images / f'{seq:06d}.jpg'
        cases.append({'label': label, 'depth_sha256': sha256(png), 'result': result,
                      'rgb': base64.b64encode(rgb.read_bytes()).decode('ascii'),
                      'depth': preview(raw, source['depthScaleM'])})
    counts = Counter()
    holdout = []
    for start, end in scope['holdout_seqs']:
        for seq in range(start, end + 1):
            row = observations[seq]
            png = images / f'{seq:06d}.png'
            spec = build_spec(sources[row['sourceEpoch']], row, png, scope)
            result = inspect_side_space(spec, read_depth_png(png))
            counts[result['direction'] or 'inconclusive'] += 1
            holdout.append({'seq': seq, 'depth_sha256': sha256(png), 'result': result})
    summary = {
        'evidence': 'saved_live_z16_original_evaluation_clock',
        'session': next(iter(sessions)), 'events_sha256': sha256(events),
        'scope_sha256': sha256(scope_file), 'scope': scope,
        'module_sha256': sha256(Path(__file__).with_name('side_space.py')),
        'holdout_frames': len(holdout), 'holdout_direction_counts': dict(counts),
        'evaluation_limit': '参数来自四张已知帧，另90帧为未参与选带的文件复查。地面、身体通行及实机连续提示待验。',
        'movement_permission': False,
    }
    for name, data in (('cases.json', results), ('holdout.json', holdout), ('summary.json', summary)):
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    write_view(out, cases, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.events, args.images, args.scope, args.out), ensure_ascii=False))


if __name__ == '__main__':
    main()
