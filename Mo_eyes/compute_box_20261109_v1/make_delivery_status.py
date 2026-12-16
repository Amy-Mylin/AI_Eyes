"""汇总本目录可复核的软件结果，物理状态一律保持待测。"""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def source(path):
    p=ROOT/path
    return {"path":str(p.resolve()),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size}


def main():
    power=json.loads((ROOT/"power_tool/results/real_idle_summary.json").read_text(encoding="utf-8"))
    geometry=json.loads((ROOT/"cager_layout/geometry_check.json").read_text(encoding="utf-8"))
    logic=json.loads((ROOT/"power_tool/results/synthetic_logic_only/synthetic_test_report.json").read_text(encoding="utf-8"))
    result={"schema":"compute-box-delivery-status/1","revision":"20261109-cager-power-preparation-v1",
            "classification":"集成条件尚不明确","manufacturing_release":False,
            "execution":{"implementation_model":"gpt-6-sol","reasoning_effort":"xhigh",
                         "Linux_record_executed_on_box":False,"SSH_used_this_round":False,
                         "hardware_operations_this_round":False},
            "results":{
                "historical_real_software_log":{"path":"power_tool/results/real_idle_summary.json","evidence_class":power["evidence_class"],
                                                "analysis_valid":power["analysis_valid"],"overall":power["overall"],
                                                "samples":power["observations"]["tegrastats_samples"]},
                "synthetic_logic":{"path":"power_tool/results/synthetic_logic_only/synthetic_test_report.json",
                                   "evidence_class":logic["evidence_class"],"case_count":len(logic["cases"])},
                "geometry_placeholder":{"path":"cager_layout/geometry_check.json","status":geometry["validation_status"],
                                        "physical_fit":geometry["physical_fit"]}},
            "source_versions":{
                "historical_tegrastats":source(Path("evidence/power_precheck_20261109/idle_tegrastats.txt")),
                "power_config":source(Path("power_tool/config.json")),
                "power_script":source(Path("power_tool/power_log.py")),
                "power_logic_check_script":source(Path("power_tool/check_logic.py")),
                "cager_parameters":source(Path("cager_layout/parameters.json")),
                "cager_model_script":source(Path("cager_layout/build_cager.py")),
                "cager_render_script":source(Path("cager_layout/render_cager.py")),
                "user_photo_manifest":source(Path("sources/user_photos/manifest.json"))},
            "physical_statuses":{"Cager_dimensions_and_mass":"PENDING","battery_port_and_carrier_DC_coordinates":"PENDING",
                                 "15V_voltage_polarity_and_reconnect":"PENDING","actual_DC_startup_and_sustained_load":"PENDING",
                                 "thermal_and_belt_contact":"PENDING","real_two_hour_endurance":"PENDING",
                                 "cable_bend_strain_relief_and_drawer_fit":"PENDING"},
            "boundaries":["VDD_IN不是DC整机功率","222Wh电芯标称与175Wh的5V额定容量均不代表15V可用Wh",
                          "CAD占位几何通过不代表实物适配","无现场供电、负载或佩戴验收"]}
    out=ROOT/"results/delivery_status.json";out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(out)


if __name__=="__main__":main()
