"""运行边界回归并保存机器可读摘要。"""
import io
import json
from pathlib import Path
import unittest

import test_navigation
import test_task_direction


def names(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from names(item)
        else:
            yield item.id()


if __name__ == "__main__":
    suite = unittest.TestSuite((unittest.defaultTestLoader.loadTestsFromModule(test_navigation),
                                unittest.defaultTestLoader.loadTestsFromModule(test_task_direction)))
    cases = list(names(suite))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    summary = {"scope": "synthetic_state_and_selected_real_frame_boundary_regression",
               "tests": cases, "run": result.testsRun, "failures": [str(x) for x, _ in result.failures],
               "errors": [str(x) for x, _ in result.errors], "passed": result.wasSuccessful(),
               "output": stream.getvalue()}
    target = Path(__file__).parent / "evidence" / "task_direction_dynamic_v1" / "validation_result.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("run", "passed", "failures", "errors")}, ensure_ascii=False))
    raise SystemExit(0 if result.wasSuccessful() else 1)
