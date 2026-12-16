"""E4b：只用眼镜加速度计判断“在走 / 没在走”，改用重力方向竖直分量和步频周期性。

E4 的 |a| 标准差 AUC 仅 0.84，原地转头会混淆。这里按因果方式（只用过去 1.2 秒）计算：
  v_std：竖直加速度（沿 1.5 秒低通重力方向投影，再减 0.5 秒均值）的标准差；
  period：竖直加速度在 0.3–0.9 秒滞后（约 1.1–3.3 Hz 步频）内的最大归一化自相关。
标签只用于评分。B3 为开发期资料，仅描述传感器可分性，不作验收。
"""
import csv, json
import numpy as np
from 共用 import ROOT, OUT

B3 = ROOT/'联网链路测试/数据/20261128_153636_1a60b7f6_B3复验'
RAW = B3/'V_4ddc13df/raw'


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return None
    ranks = np.argsort(np.argsort(np.r_[pos, neg]))+1
    return float((ranks[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))


def main():
    labels = json.loads((B3/'labels.json').read_bytes())
    iv = [dict(kind=i['kind'], a=int(i['start_ns'])*1e-9, b=int(i['end_ns'])*1e-9) for i in labels['intervals']]
    with open(RAW/'accel.csv', encoding='utf8') as f:
        acc = list(csv.DictReader(f))
    ta = np.array([int(r['sensor_ns']) for r in acc])*1e-9
    A = np.array([[float(r['x']), float(r['y']), float(r['z'])] for r in acc])
    # 均匀重采样到 100 Hz
    tg = np.arange(ta[0], ta[-1], .01)
    Ag = np.stack([np.interp(tg, ta, A[:, i]) for i in range(3)], axis=1)

    def causal_mean(x, n):
        c = np.cumsum(np.r_[np.zeros((1,)+x.shape[1:]), x], axis=0)
        out = np.empty_like(x)
        for i in range(len(x)):
            a = max(0, i-n+1)
            out[i] = (c[i+1]-c[a])/(i+1-a)
        return out
    g = causal_mean(Ag, 150)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    vert = np.sum(Ag*g, axis=1)
    vert = vert-causal_mean(vert, 50)
    times, vstd, period = [], [], []
    for i in range(120, len(tg), 10):
        w = vert[i-120:i]
        w = w-w.mean()
        s = float(w.std())
        ac = np.correlate(w, w, 'full')[len(w)-1:]
        ac = ac/ac[0] if ac[0] > 0 else ac*0
        times.append(tg[i])
        vstd.append(s)
        period.append(float(ac[30:90].max()))
    times, vstd, period = map(np.array, (times, vstd, period))

    def kind_at(x):
        for i in iv:
            if i['a'] <= x < i['b']:
                return i['kind']
        return None

    def settled(x):
        return any(i['a']+1.2 <= x < i['b'] for i in iv)
    kinds = np.array([kind_at(x) for x in times], dtype=object)
    ok = np.array([settled(x) for x in times])
    walk = ok & np.isin(kinds, ['walk', 'walk_head_turn'])
    rest = ok & np.isin(kinds, ['still', 'head_turn'])
    combo = vstd*np.clip(period, 0, None)
    res = {}
    for name, f in (('竖直标准差', vstd), ('周期性', period), ('竖直标准差×周期性', combo)):
        res[name] = dict(auc=auc(f[walk], f[rest]),
                         walking_p05=float(np.quantile(f[walk], .05)), walking_p50=float(np.median(f[walk])),
                         rest_p50=float(np.median(f[rest])), rest_p95=float(np.quantile(f[rest], .95)),
                         rest_max=float(f[rest].max()),
                         head_turn_max=float(f[ok & (kinds == 'head_turn')].max()))
    # 三态判定：确定在走 / 确定没走 / 不确定（中间带），统计各类窗口落在哪里
    lo, hi = float(np.quantile(combo[rest], .99)), float(np.quantile(combo[walk], .05))
    three = dict(rest_upper=lo, walk_lower=hi,
                 walk_windows=dict(n=int(walk.sum()), called_walk=int(np.sum(combo[walk] > max(lo, hi))),
                                   uncertain=int(np.sum((combo[walk] <= max(lo, hi)) & (combo[walk] > min(lo, hi)))),
                                   called_rest=int(np.sum(combo[walk] <= min(lo, hi)))),
                 rest_windows=dict(n=int(rest.sum()), called_rest=int(np.sum(combo[rest] <= min(lo, hi))),
                                   uncertain=int(np.sum((combo[rest] > min(lo, hi)) & (combo[rest] <= max(lo, hi)))),
                                   called_walk=int(np.sum(combo[rest] > max(lo, hi)))))
    out = dict(note='B3 开发资料；1.2 秒因果窗；过渡后 1.2 秒内窗口不计', features=res, three_state=three)
    (OUT/'E4b_IMU步态判别.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
