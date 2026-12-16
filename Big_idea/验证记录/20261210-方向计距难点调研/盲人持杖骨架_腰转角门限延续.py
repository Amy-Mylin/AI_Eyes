import glob, os, sys, json
import numpy as np
FPS=60; PEL, RH, LH = 0, 15, 19
def wrap(a): return (a+180.0)%360.0-180.0
res = {}
for thr in (10, 15, 20, 30):
    for h in (1, 2, 3, 5):
        res.setdefault(f"{h}s", {})[f"hybrid_thr{thr}"] = []
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.npy"))):
    j = np.load(path); xy = j[:, :, :2]; pel = xy[:, PEL]; hip = xy[:, LH] - xy[:, RH]
    yaw = np.unwrap(np.arctan2(hip[:, 0], -hip[:, 1])); sm = np.convolve(yaw, np.ones(FPS)/FPS, mode="same"); n = len(j)
    def travel(t):
        if t - FPS < 0: return None
        v = pel[t] - pel[t-FPS]
        return None if np.linalg.norm(v) < 0.25 else np.degrees(np.arctan2(v[1], v[0]))
    for t0 in range(FPS, n, FPS//4):
        d0 = travel(t0)
        if d0 is None: continue
        for h in (1, 2, 3, 5):
            t1 = t0 + h*FPS
            if t1 >= n - FPS//2: continue
            d1 = travel(t1)
            if d1 is None: continue
            dp = np.degrees(sm[t1] - sm[t0])
            for thr in (10, 15, 20, 30):
                est = d0 + dp if abs(dp) >= thr else d0
                res[f"{h}s"][f"hybrid_thr{thr}"].append(abs(wrap(est - d1)))
out = {h: {k: {"n": len(v), "P50": round(float(np.percentile(v, 50)), 2), "P90": round(float(np.percentile(v, 90)), 2)} for k, v in d.items()} for h, d in res.items()}
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False))
