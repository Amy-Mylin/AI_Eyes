"""核现有轻量模型的具名正例与漏检回退，输入为已存同模式RGB。"""
import json
from pathlib import Path
import time

from light_classifier import LightClassifier
from object_naming import Target


def main():
    root=Path(__file__).resolve().parent
    folder=root/'results'/('light_acceptance_check_'+time.strftime('%H%M%S'))
    folder.mkdir(exist_ok=False)
    log=(folder/'worker.log').open('x')
    worker=LightClassifier(root,log)
    results=[]
    try:
        ready=worker.wait_ready()
        for name,image,roi in [('chair','wearable_chair_full.jpg',[350,365,415,460]),
                               ('box','box_full.jpg',[275,245,405,290])]:
            target=Target('stored-'+name,1,name,1)
            now=time.monotonic_ns()
            worker.submit(target,root/'data'/image,roi,dict(sourceRef='stored-'+name,deadlineNs=now+500_000_000))
            while worker.future is not None and not worker.future.done():time.sleep(.005)
            value=worker.poll(target,time.monotonic_ns())
            results.append(dict(case=name,elapsed_ms=(time.monotonic_ns()-now)/1e6,result=value,
                                raw_response=worker.cached,
                                roi_source='本轮同模式原图的开发支持框，非新现场标定'))
        (folder/'summary.json').write_text(json.dumps(dict(ready=ready,results=results),ensure_ascii=False,indent=2))
        print(json.dumps(results,ensure_ascii=False))
        if not results[0]['result'] or results[0]['result']['name']!='椅子':raise RuntimeError('椅子具名正例未通过')
    finally:
        worker.close();log.close()


if __name__=='__main__':main()
