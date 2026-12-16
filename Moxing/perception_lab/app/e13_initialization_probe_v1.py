"""保留E十类状态扩展输出，仅检验初始化；没有梯度更新或质量验收。"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch

from semantic13_development_v1 import BACK, HEAD, ROOT, read, save, sha
from semantic13_smoke_v1 import pair

OUT = ROOT / "results/e13_initialization_probe_v1"
DEST = ROOT / "models/e13_initialization_probe_v1"


def continuous(raw, tx):
    ih, iw = tx["tensor_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    h, w = tx["reference_hw"]
    logits = cv2.resize(raw, (iw, ih), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(logits[top:top+nh,left:left+nw], (w,h), interpolation=cv2.INTER_LINEAR)


def main():
    if OUT.exists() or DEST.exists():
        raise FileExistsError("已做过此初始化检查，不覆盖或自动重试")
    OUT.mkdir(parents=True)
    DEST.mkdir(parents=True)
    config = read(ROOT / "configs/semantic13_development_v1/contract.json")
    source_path = ROOT / config["E_baseline"]["checkpoint"]
    assert sha(source_path) == config["E_baseline"]["sha256"]
    from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    saved = torch.load(source_path, map_location="cpu", weights_only=False)
    def build(nc):
        trainer = object.__new__(SemanticSegmentationTrainer)
        trainer.data = {"nc":nc,"channels":3,"names":{i:str(i) for i in range(nc)}}
        trainer.args = SimpleNamespace(cls_remap=False)
        m = trainer.get_model(cfg=copy.deepcopy(saved["yaml"]), weights=None, verbose=False)
        m.model[-1].export = False
        return m
    E, expanded = build(10), build(13)
    E.load_state_dict(saved["state_dict"], strict=True)
    state = expanded.state_dict()
    mapping = list(range(10)) + [5,5,8]
    for key in state:
        state[key].copy_(saved["state_dict"][key][mapping] if key in HEAD else saved["state_dict"][key])
    expanded.load_state_dict(state, strict=True)
    assert all(torch.equal(state[k], saved["state_dict"][k]) for k in state if k not in HEAD)
    assert all(torch.equal(state[k][:10], saved["state_dict"][k]) for k in HEAD)
    expanded.names = {int(k):v for k,v in config["names"].items()}
    E.to("cuda").eval()
    expanded.to("cuda").eval()
    rows=[]
    for sid in ["X01","X14","N04A01","N04A03"]:
        item=next(x for x in config["items"] if x["id"]==sid)
        array,_,tx=pair(item)
        with torch.inference_mode():
            x=torch.from_numpy(array).to("cuda")
            old,new=E(x),expanded(x)
            old=old[0] if isinstance(old,tuple) else old
            new=new[0] if isinstance(new,tuple) else new
        a,b=old[0].cpu().numpy().transpose(1,2,0),new[0].cpu().numpy().transpose(1,2,0)
        raw_close=bool(np.allclose(a,b[:,:,:10],rtol=1e-5,atol=1e-5))
        ac,bc=continuous(a,tx),continuous(b,tx)
        old_mask=ac.argmax(2).astype(np.uint8)
        new_mask=bc.argmax(2).astype(np.uint8)
        difference=int((old_mask!=BACK[new_mask]).sum())
        Image.fromarray(old_mask).save(OUT/f'{sid}_E.png')
        Image.fromarray(new_mask).save(OUT/f'{sid}_expanded13.png')
        rows.append({"id":sid,"input_image_sha256":item['binding']['image'],
                     "old10_raw_allclose":raw_close,"raw_max_abs_error":float(np.max(np.abs(a-b[:,:,:10]))),
                     "old10_continuous_restored_allclose":bool(np.allclose(ac,bc[:,:,:10],rtol=1e-5,atol=1e-5)),
                     "parent_mask_different_pixels":difference,"original_pixels":int(old_mask.size)})
        del x,old,new,ac,bc
    passed=all(x['old10_raw_allclose'] and x['old10_continuous_restored_allclose'] and x['parent_mask_different_pixels']==0 for x in rows)
    checkpoint=DEST/'E_expanded13_initial.pt'
    if passed:
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in expanded.state_dict().items()},
                    'yaml':expanded.yaml,'names':expanded.names,'nc':13,'schema_version':'pilot-v0.3-draft1',
                    'source_E_sha256':sha(source_path),'row_mapping':mapping,
                    'artifact_role':'initialization_only_no_new_training'},checkpoint)
    result={'initialization_gate_passed':passed,'rows':rows,'copied_output_row_mapping':mapping,
            'non_output_state_exact':True,'old10_output_rows_exact':True,'new_optimizer_steps':0,
            'new_E_forwards':4,'new_expanded13_forwards':4,'no_default_change':True,
            'probability_equivalence':False,'probability_note':'复制通道改变softmax分母；仅保留初始硬分类，不声称概率、CE或梯度等价。argmax同分取最小ID，不减log(k)。',
            'training_history_note':'继承E既往520步项目训练，不能与fresh ADE初始化声称相同总训练量',
            'quality_accepted':False,'training_started':False,'source_E_sha256':sha(source_path),
            'checkpoint':checkpoint.relative_to(ROOT).as_posix() if passed else None,
            'checkpoint_sha256':sha(checkpoint) if passed else None,
            'script_sha256':sha(Path(__file__))}
    save(OUT/'result.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
