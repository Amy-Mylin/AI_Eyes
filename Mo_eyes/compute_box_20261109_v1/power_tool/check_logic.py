"""生成纯合成夹具并覆盖正常、失效、恢复与畸形输入。"""
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from power_log import evaluate

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"synthetic_logic_only";OUT.mkdir(parents=True,exist_ok=True)
BASE=datetime(2026,11,9,10,0,0)
FIELDS=["timestamp","phase","measurement_point","voltage_V","current_A"]
TFIELDS=["timestamp","phase","sensor_location","temperature_C"]
EFIELDS=["timestamp","phase","event","detail"]


def stamp(t):return (BASE+timedelta(seconds=t)).isoformat()+"+08:00"


def write(path,fields,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def make(case):
    folder=OUT/case;folder.mkdir(exist_ok=True)
    dc=[];temp=[]
    step=1 if case in ("bad_time_dense","short_stage_interrupt") else 5
    for t in range(0,7241,step):
        phase="startup" if t<10 else "sustained" if t<20 else "thermal" if t<30 else "endurance"
        voltage=15; current=2; heat=35
        if case=="voltage_drop_recovery" and t==100:voltage=8.5
        if case=="over_power" and t==100:current=3.2
        if case=="usb_over_power" and t==100:current=3.2
        if case=="high_voltage" and t==100:voltage=20
        if case=="over_temperature" and t==25:heat=65
        if case=="missing_sample" and t==100:continue
        if case=="thermal_gap" and t==25:heat=None
        dc.append(dict(timestamp=stamp(t),phase=phase,measurement_point="carrier_DC_input",voltage_V=voltage,current_A=current))
        if heat is not None:temp.append(dict(timestamp=stamp(t),phase=phase,sensor_location="belt_contact_candidate",temperature_C=heat))
    if case=="empty":dc=[];temp=[]
    if case=="single_point":dc=dc[:1];temp=temp[:1]
    if case=="nan":dc[1]["voltage_V"]="NaN"
    if case=="malformed":dc[1]["voltage_V"]="bad"
    if case=="backward":dc[2]["timestamp"]=stamp(4)
    if case=="bad_time_dense":dc[100]["timestamp"]="not-a-time"
    if case=="short_stage_interrupt":dc[500]["phase"]="sustained"
    if case=="phase_single_point":dc[1]["phase"]="sustained"
    if case=="usb_only":
        for r in dc:r["measurement_point"]="USB_C1_output"
    if case=="usb_over_power":dc[20]["measurement_point"]="USB_C1_output"
    if case=="dual_point":
        dc=[r2 for r in dc for r2 in (r,dict(r,measurement_point="USB_C1_output",current_A=1.95))]
    if case=="dual_probe":
        temp=[r2 for r in temp for r2 in (r,dict(r,sensor_location="case_air_candidate",temperature_C=32))]
    if case=="discontinuous_endurance":
        for r in dc:
            if r["timestamp"]==stamp(500):r["phase"]="sustained"
    dc_path=folder/"synthetic_dc.csv";temp_path=folder/"synthetic_temperature.csv"
    write(dc_path,FIELDS,dc);write(temp_path,TFIELDS,temp)
    events_path=folder/"synthetic_events.csv"
    events=[]
    if case=="voltage_drop_recovery":
        events=[dict(timestamp=stamp(100),phase="endurance",event="power_loss",detail="synthetic fault"),
                dict(timestamp=stamp(105),phase="endurance",event="recovery",detail="synthetic recovery")]
    write(events_path,EFIELDS,events)
    cfg=json.loads((ROOT/"config.json").read_text(encoding="utf-8"))
    cfg["exploratory_thresholds_not_frozen"]["temperature_limit_C"]=60
    config_path=folder/"synthetic_config.json"
    config_path.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
    args=SimpleNamespace(config=str(config_path),tegrastats=None,dc=str(dc_path),temperature=str(temp_path),events=str(events_path),synthetic=True)
    result=evaluate(args)
    (folder/"synthetic_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result


def main():
    expectations={"normal_2h":("UNKNOWN",False,False),"voltage_drop_recovery":("FAIL",True,True),
                  "over_power":("FAIL",True,False),"over_temperature":("FAIL",True,False),
                  "usb_over_power":("FAIL",True,False),"high_voltage":("FAIL",True,False),
                  "missing_sample":("UNKNOWN",False,False),"empty":("UNKNOWN",False,False),
                  "single_point":("UNKNOWN",False,False),"nan":("UNKNOWN",False,False),
                  "malformed":("UNKNOWN",False,False),"backward":("UNKNOWN",False,False),
                  "usb_only":("UNKNOWN",False,False),"phase_single_point":("UNKNOWN",False,False),
                  "thermal_gap":("UNKNOWN",False,False),"dual_point":("UNKNOWN",False,False),
                  "dual_probe":("UNKNOWN",False,False),"discontinuous_endurance":("UNKNOWN",False,False),
                  "bad_time_dense":("UNKNOWN",False,False),"short_stage_interrupt":("UNKNOWN",False,False)}
    report={"evidence_class":"synthetic_logic_only","cases":{}}
    for case,(overall,latched,recovery) in expectations.items():
        r=make(case)
        assert r["overall"]==overall,(case,"overall",r["overall"])
        assert r["failure_latched"]==latched,(case,"latched")
        assert r["observations"]["current_recovery_seen"]==recovery,(case,"recovery")
        if case=="normal_2h":
            assert r["phase_status"]["endurance"]=="PROVISIONAL_PASS"
            assert r["phase_status"]["thermal"]=="PROVISIONAL_PASS"
        if case=="voltage_drop_recovery":assert r["phase_status"]["endurance"]=="FAIL"
        if case in ("missing_sample","nan","malformed","backward","empty","single_point"):
            assert r["data_issues"],(case,"missing data issue")
        if case=="usb_only":assert all(v=="UNKNOWN" for v in r["phase_status"].values())
        if case=="phase_single_point":assert r["phase_status"]["startup"]=="UNKNOWN"
        if case=="thermal_gap":assert r["phase_status"]["thermal"]=="UNKNOWN"
        if case=="usb_over_power":assert r["phase_status"]["endurance"]=="FAIL"
        if case in ("dual_point","dual_probe"):
            assert r["phase_status"]["endurance"]=="PROVISIONAL_PASS",(case,r["data_issues"][:3])
        if case=="dual_point":
            assert r["dc_stats_by_measurement_point_and_phase"]["USB_C1_output"]["endurance"]["mean_W"]==29.25
            assert r["dc_stats_by_measurement_point_and_phase"]["carrier_DC_input"]["endurance"]["mean_W"]==30
        if case=="discontinuous_endurance":assert r["phase_status"]["endurance"]=="UNKNOWN"
        if case=="bad_time_dense":
            wh=r["dc_stats_by_measurement_point_and_phase"]["carrier_DC_input"]["endurance"]["integrated_Wh_contiguous_only"]
            assert abs(wh-(7210-2)*30/3600)<.0001,(case,wh)
        if case=="short_stage_interrupt":assert r["phase_status"]["endurance"]=="UNKNOWN"
        report["cases"][case]={"overall":r["overall"],"failure_latched":r["failure_latched"],
                               "data_issue_count":len(r["data_issues"]),"phase_status":r["phase_status"]}
    (OUT/"synthetic_test_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"synthetic logic: {len(expectations)} cases passed; physical validation PENDING")


if __name__=="__main__":main()
