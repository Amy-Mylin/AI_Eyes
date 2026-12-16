from pathlib import Path
import hashlib,sys,json
base=Path('A_Eyes_Online/联网链路测试/整机联调/佩戴现场采集').resolve()
p=base/'时序观测候选'
sys.path[:0]=[str(p),str(base)]
from capture_notes import summarize_for_page
import build_box
def stamp(t):
    return int(round(t*1e9))
def row(t,y=False,expired=False):
    return dict(output_host_ns=stamp(t),validity_deadline_host_ns=stamp(t if expired else t+0.21),pose_status='tracked',direction_xy=([1,0] if y else None))
def mark(label,t):
    return dict(label=label,box_received_ns=stamp(t),source='companion')
def test(rows,marks,end):
    notes,lines=summarize_for_page(rows,marks,stamp(1),stamp(end),'stop_requested')
    assert len(lines)==3
    assert notes['first_valid_direction_ns'] is None and notes['valid_direction']==0
    assert not notes['last_stop_observation']['evaluable']
    assert all('2.00 秒首次有走向' not in s and '持续可用' not in s for s in lines)
    return lines
r=[row(1.1),row(2.9),row(3.1,True)]
withheld=test(r,[],3)
mark_after_stop=test(r,[mark('停稳',2.91),mark('左转',3.01)],3)
expired=test([row(1.1,True,True),row(1.2,True,True),row(3.01,True)],[],3)
states,lines=summarize_for_page([row(1.1,True),row(1.2),row(3.1,True)],[mark('停稳',1.2)],stamp(1),stamp(3),'stop_requested')
assert states['first_valid_direction_ns']==stamp(1.1) and states['valid_direction']==1 and states['withdrawals']==1
assert not states['last_stop_observation']['evaluable']
src=build_box.candidate_source()
assert 'reported=findings(kept,marks)' not in src and 'valid_direction=notes' in src
print(json.dumps(dict(offline_only=True,sha256=hashlib.sha256(src.encode()).hexdigest(),no_mark=withheld,marks=mark_after_stop,expired=expired,inside_window=lines),ensure_ascii=False,indent=2))
