"""只用合成输入验证计算与失败撤销；不把这些数值当作真实眼镜。"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PACKAGE = Path(__file__).resolve().parent.parent
SCRIPT = PACKAGE / "scripts" / "check_design.py"


def fixture(root):
    # 合成的质量、坐标和受力专用于回归，不代表任何现有器件。
    sources = []
    for scope in ("front", "top", "left", "right", "rear"):
        path = root / (scope + ".svg")
        path.write_text(f"<svg><!-- synthetic {scope} --></svg>\n", encoding="utf-8")
        sources.append({"id": "r1_" + scope, "path": path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "evidence_type": "r1_view", "scope": scope})
    return {"schema": "glasses-design-input.v1", "version": "synthetic-test-1",
            "evidence_kind": "synthetic_fixture",
            "source_root": str(root.resolve()), "sources": sources,
            "parts": [{"id": "synthetic_body", "name": "合成质量块", "role": "test_only", "quantity": 1,
                       "included_in_head_mass": True, "mass_g": 100, "mass_basis": "design_assumption",
                       "center_mm": [0, 0, 0], "center_basis": "design_assumption",
                       "envelope_mm": [10, 10, 10], "envelope_basis": "design_assumption",
                       "source_ids": [], "unknowns": [], "critical": True}],
            "connections": [],
            "supports": {"points_mm": [[0, 50, 0], [-50, -50, 0], [50, -50, 0]],
                         "cable_force_n": [0, 0, 0], "cable_application_mm": [0, 0, 0]},
            "approvals": {"appearance_confirmed": False, "formal_cad_authorized": False},
            "design_checks": [{"id": "all_components_included", "category": "coverage",
                               "status": "documented", "source_ids": ["r1_front"],
                               "detail": "合成测试只有一个质量块；清单完整性仅对合成模型成立"}]}


class DesignCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = fixture(self.root)
        self.input = self.root / "input.json"
        self.out = self.root / "result"

    def run_check(self):
        self.input.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run([sys.executable, str(SCRIPT), "--input", str(self.input), "--out", str(self.out)],
                              capture_output=True, text=True)
        report = json.loads((self.out / "readiness.json").read_text(encoding="utf-8"))
        return proc, report

    def test_complete_synthetic_mass_and_reactions(self):
        proc, report = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(report["software_status"], "passed")
        self.assertEqual(report["design_status"], "awaiting_physical_validation")
        self.assertEqual(report["mass"]["assembly_total_g"], 100)
        self.assertEqual(report["mass"]["assembly_center_mm"], [0, 0, 0])
        self.assertAlmostEqual(sum(report["support"]["reactions_n"]), 0.980665)
        for actual, expected in zip(report["support"]["reactions_n"],
                                    (0.4903325, 0.24516625, 0.24516625)):
            self.assertAlmostEqual(actual, expected, places=8)
        self.assertTrue(report["tool_version"])
        self.assertEqual(report["check_design_sha256"], hashlib.sha256(SCRIPT.read_bytes()).hexdigest())
        self.assertEqual(report["support"]["negative_reaction_points"], [])
        self.assertFalse(report["manufacturing_release"])
        self.assertFalse(report["balance_verified"])
        self.assertFalse(report["wearing_verified"])

    def test_missing_mass_keeps_only_known_subtotal(self):
        self.data["parts"].append({**self.data["parts"][0], "id": "missing", "name": "缺质量件",
                                   "mass_g": None, "mass_basis": "unknown", "center_mm": None,
                                   "center_basis": "unknown", "unknowns": ["尚未称重和定位"]})
        proc, report = self.run_check()
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(report["design_status"], "awaiting_physical_inputs")
        self.assertEqual(report["mass"]["known_head_subtotal_g"], 100)
        self.assertIsNone(report["mass"]["assembly_total_g"])
        self.assertEqual(report["support"]["status"], "not_calculated")

    def test_source_tamper_revokes_old_success_then_recovers(self):
        first, good = self.run_check()
        self.assertEqual(first.returncode, 0)
        (self.root / "front.svg").write_text("tampered", encoding="utf-8")
        failed, bad = self.run_check()
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(bad["software_status"], "failed")
        self.assertIsNone(bad["mass"])
        self.assertNotEqual(good["run_id"], bad["run_id"])
        self.assertIn("失败原因", (self.out / "review.md").read_text(encoding="utf-8"))
        self.data["sources"][0]["sha256"] = hashlib.sha256((self.root / "front.svg").read_bytes()).hexdigest()
        recovered, result = self.run_check()
        self.assertEqual(recovered.returncode, 0)
        self.assertEqual(result["software_status"], "passed")

    def test_invalid_values_rejected(self):
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value):
                self.data["parts"][0]["mass_g"] = value
                proc, report = self.run_check()
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(report["software_status"], "failed")

    def test_negative_ear_reaction_is_reported(self):
        self.data["parts"][0]["center_mm"] = [100, -50, 0]
        proc, report = self.run_check()
        self.assertEqual(proc.returncode, 0)
        self.assertIn("left_ear", report["support"]["negative_reaction_points"])
        self.assertIn("negative_reaction:left_ear", report["missing_items"])

    def test_degenerate_support_rejected(self):
        self.data["supports"]["points_mm"] = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
        proc, report = self.run_check()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("共线", report["failure_reasons"][0])

    def test_cable_moment_changes_reactions(self):
        _, base = self.run_check()
        self.data["supports"]["cable_force_n"] = [0, 0, -0.1]
        self.data["supports"]["cable_application_mm"] = [100, -50, 0]
        proc, cable = self.run_check()
        self.assertEqual(proc.returncode, 0)
        self.assertAlmostEqual(sum(cable["support"]["reactions_n"]), 1.080665)
        for actual, expected in zip(cable["support"]["reactions_n"],
                                    (0.4903325, 0.19516625, 0.39516625)):
            self.assertAlmostEqual(actual, expected, places=8)
        self.assertNotEqual(base["support"]["reactions_n"], cable["support"]["reactions_n"])

    def test_all_masses_known_without_centers_keeps_total_only(self):
        self.data["parts"][0]["center_mm"] = None
        self.data["parts"][0]["center_basis"] = "unknown"
        self.data["parts"][0]["unknowns"] = ["合成质心未知"]
        proc, report = self.run_check()
        self.assertEqual(proc.returncode, 0)
        self.assertTrue(report["mass"]["assembly_mass_complete"])
        self.assertFalse(report["mass"]["assembly_center_complete"])
        self.assertEqual(report["mass"]["assembly_total_g"], 100)
        self.assertIsNone(report["mass"]["assembly_center_mm"])
        self.assertEqual(report["support"]["status"], "not_calculated")

    def test_not_applicable_is_reasoned_but_not_missing(self):
        self.data["design_checks"].append({"id": "synthetic_na", "category": "test_only",
                                           "status": "not_applicable", "source_ids": ["r1_front"],
                                           "detail": "合成单块不含该功能"})
        proc, report = self.run_check()
        self.assertEqual(proc.returncode, 0)
        self.assertFalse(any("synthetic_na" in item for item in report["missing_items"]))
        self.data["design_checks"][-1]["source_ids"] = []
        proc, report = self.run_check()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("not_applicable", report["failure_reasons"][0])

    def test_missing_view_rejected(self):
        self.data["sources"] = self.data["sources"][:-1]
        proc, report = self.run_check()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("五视图", report["failure_reasons"][0])

    def test_single_axis_reference_probe_does_not_create_center(self):
        part = self.data["parts"][0]
        part["mass_g"] = 4
        part["mass_basis"] = "factory_reference"
        part["source_ids"] = ["r1_front"]
        part["center_mm"] = None
        part["center_basis"] = "unknown"
        part["unknowns"] = ["真实三维质心未测"]
        self.data["analysis_probes"] = [{"id": "sc_x_reference", "part_id": "synthetic_body",
                                          "axis": "x", "coordinate_mm": 54,
                                          "coordinate_basis": "design_assumption", "source_ids": ["r1_front"],
                                          "description": "合成单轴参考"}]
        proc, report = self.run_check()
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(report["analysis_probes"][0]["single_part_axis_mass_moment_gmm"], 216)
        self.assertIsNone(report["mass"]["assembly_center_mm"])
        self.assertEqual(report["mass"]["assembly_total_g"], 4)
        self.assertEqual(report["support"]["status"], "not_calculated")

    def test_malformed_record_revokes_success_and_recovers(self):
        first, good = self.run_check()
        self.assertEqual(first.returncode, 0)
        saved = self.data["parts"][0]
        self.data["parts"][0] = "bad-record"
        failed, bad = self.run_check()
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(bad["software_status"], "failed")
        self.assertIsNone(bad["mass"])
        self.assertNotEqual(good["run_id"], bad["run_id"])
        self.data["parts"][0] = saved
        recovered, result = self.run_check()
        self.assertEqual(recovered.returncode, 0)
        self.assertEqual(result["software_status"], "passed")

    def test_zero_dimensions_and_length_rejected(self):
        self.data["parts"][0]["envelope_mm"] = [10, 0, 10]
        proc, report = self.run_check()
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(report["software_status"], "failed")
        self.data["parts"][0]["envelope_mm"] = [10, 10, 10]
        self.data["connections"] = [{"id": "synthetic_wire", "from_part": "synthetic_body",
                                     "to_part": "synthetic_body", "interface_type": "test_only",
                                     "connector_envelope_mm": [1, 1, 1], "route_length_mm": 0,
                                     "min_bend_radius_mm": 1, "source_ids": [],
                                     "unknowns": [], "verified": False}]
        proc, report = self.run_check()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("长度", report["failure_reasons"][0])

    def test_malformed_objects_in_each_collection_rejected(self):
        for key in ("sources", "parts", "connections", "design_checks", "analysis_probes"):
            with self.subTest(collection=key):
                saved = self.data.get(key)
                self.data[key] = ["bad-record"]
                proc, report = self.run_check()
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(report["software_status"], "failed")
                if saved is None:
                    del self.data[key]
                else:
                    self.data[key] = saved

    def test_source_type_enum_rejected(self):
        self.data["sources"][0]["evidence_type"] = "invented_type"
        proc, report = self.run_check()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("来源类型", report["failure_reasons"][0])

    def test_external_endpoint_mass_not_counted_as_head_gap(self):
        self.data["parts"].append({**self.data["parts"][0], "id": "external_endpoint",
                                   "name": "合成外部端点", "included_in_head_mass": False,
                                   "mass_g": None, "mass_basis": "unknown",
                                   "center_mm": None, "center_basis": "unknown",
                                   "envelope_mm": None, "envelope_basis": "unknown",
                                   "unknowns": ["外部端点待核"]})
        proc, report = self.run_check()
        self.assertEqual(proc.returncode, 0)
        self.assertNotIn("external_endpoint.mass", report["missing_items"])
        self.assertNotIn("external_endpoint.center", report["missing_items"])
        self.assertIn("external_endpoint.envelope", report["missing_items"])

    def test_mass_arithmetic_overflow_rejected_without_nonfinite_json(self):
        self.data["parts"][0]["mass_g"] = 1e308
        self.data["parts"][0]["quantity"] = 2
        proc, report = self.run_check()
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(report["software_status"], "failed")
        raw = (self.out / "readiness.json").read_text(encoding="utf-8")
        self.assertNotIn("Infinity", raw)
        self.assertNotIn("NaN", raw)

    def test_horizontal_cable_requires_unmodelled_constraint(self):
        self.data["supports"]["cable_force_n"] = [0.2, 0.1, 0]
        self.data["supports"]["cable_application_mm"] = [50, -20, 10]
        proc, report = self.run_check()
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(report["support"]["status"], "unsupported_horizontal_constraint")
        self.assertIsNone(report["support"]["reactions_n"])
        self.assertAlmostEqual(report["support"]["yaw_moment_unbalanced_nmm"], 9)


if __name__ == "__main__":
    unittest.main()
