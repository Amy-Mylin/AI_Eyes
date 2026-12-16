import csv, sys, statistics as st
for label, p in [("D", sys.argv[1]), ("B3", sys.argv[2])]:
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    runs, cur, start = [], None, None
    for r in rows:
        t = int(r["sensor_ns"]); s = r["status"]
        bad = s != "tracked"
        if bad and cur is None: cur = t
        if not bad and cur is not None:
            runs.append((t - cur) / 1e9); cur = None
    total = (int(rows[-1]["sensor_ns"]) - int(rows[0]["sensor_ns"])) / 1e9
    runs.sort()
    print(label, "total_s=%.1f" % total, "untracked_runs=%d" % len(runs), "sum_s=%.1f" % sum(runs),
          "median_s=%.2f" % st.median(runs), "p90_s=%.2f" % runs[int(0.9 * (len(runs) - 1))], "max_s=%.2f" % runs[-1])
