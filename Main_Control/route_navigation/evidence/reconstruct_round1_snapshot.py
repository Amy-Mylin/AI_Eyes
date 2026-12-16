"""以冻结基线和局部共识变更重建第一轮源码，并核对执行时SHA。"""
from pathlib import Path
import hashlib
import json

directory = Path(__file__).resolve().parents[1]
base = (directory / "evidence/baseline_navigation.py").read_text(encoding="utf-8")
current = (directory / "navigation.py").read_text(encoding="utf-8")
start = "        if len(z) < 16:"
end = '        ci = calibration["color"]'
bs, be = base.index(start), base.index(end, base.index(start))
cs, ce = current.index(start), current.index(end, current.index(start))
recovered = base[:bs] + current[cs:ce] + base[be:]
quality_start = '        quality = {"matches": len(matches)'
quality_end = '        query_xyz = '
bs, be = recovered.index(quality_start), recovered.index(quality_end, recovered.index(quality_start))
cs, ce = current.index(quality_start), current.index(quality_end, current.index(quality_start))
recovered = recovered[:bs] + current[cs:ce] + recovered[be:]
(directory / "evidence/candidate_round1_navigation.py").write_bytes(recovered.encode("utf-8"))
(directory / "evidence/candidate_round2_navigation.py").write_bytes(current.encode("utf-8"))
for number in (1, 2):
    file = directory / f"evidence/candidate_round{number}_navigation.py"
    actual = hashlib.sha256(file.read_bytes()).hexdigest()
    expected = json.loads((directory / f"evidence/dynamic_candidate_round{number}_result.json").read_text(encoding="utf-8"))["locator_sha256"]
    print(number, actual, expected, actual == expected)
    if actual != expected:
        raise ValueError("snapshot_hash_mismatch")
