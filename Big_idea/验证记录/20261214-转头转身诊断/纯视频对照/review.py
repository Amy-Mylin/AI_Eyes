"""生成供人工复核的静音短片和本地页面，和评分完全隔离。"""
from windows import *
import cv2 as cv
import subprocess
from collections import defaultdict
cv.setNumThreads(2)
VID=OUT/'clips'

def export():
    VID.mkdir(exist_ok=True)
    for n in CLOCK:
        # 按时间在内存中复用侧拍帧，避免重复回到关键帧。
        cap=cv.VideoCapture(str(SIDES[n]));fps=cap.get(5)
        jobs=[(identity(n,s),s,h)for name,s,h in tasks()if name==n]
        requested={int(round((s+i/15)*fps)) for tag,s,h in jobs for i in range(30)}
        lookup={}
        for j in range(max(requested)+1):
            assert cap.grab()
            if j in requested:
                ok,im=cap.retrieve();assert ok
                lookup[j]=cv.resize(im,(640,360),interpolation=cv.INTER_AREA)
        cap.release()
        ims,t,_,_=read(n)
        for tag,s,h in jobs:
            proc=subprocess.Popen(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-f','rawvideo',
                '-pix_fmt','bgr24','-s','1120x360','-r','15','-i','pipe:0','-an','-vcodec','libx264',
                '-threads','3','-crf','23','-preset','veryfast','-pix_fmt','yuv420p','-movflags','faststart',
                '-y',str(VID/(tag+'.mp4'))],stdin=subprocess.PIPE)
            for i in range(30):
                a=lookup[int(round((s+i/15)*fps))]
                u=h+i/15;k=np.argmin(abs(t-u))
                if abs(t[k]-u)>.05:
                    v=np.full((360,480,3),36,np.uint8)
                    cv.putText(v,'GAP',(186,188),cv.FONT_HERSHEY_SIMPLEX,1,(175,175,175),2,cv.LINE_AA)
                else:v=cv.cvtColor(cv.resize(ims[k,0],(480,360),interpolation=cv.INTER_AREA),cv.COLOR_GRAY2BGR)
                proc.stdin.write(np.hstack((a,v)).tobytes())
            proc.stdin.close();assert proc.wait()==0
        print(n,len(jobs),flush=True)
def page():
    meta={identity(n,s):dict(code=n,sec=s,cam=h,actions={},directions={})for n,s,h in tasks()}
    for fn in ['actions','agreement','joint','leave_one_video_out']:
        for row in readcsv((OUT/(fn+'.csv')).read_bytes()):
            x=meta[row['tag']]
            x['truth']=row['truth'];x['actions'][row['method']]=row['pred']
    for row in readcsv((OUT/'heading.csv').read_bytes()):
        x=meta[row['tag']]
        x['ref']=float(row['ref']) if row['ref'] else None
        x['directions'][row['method']]=[float(row[k]) if row[k] else None for k in ['estimate','error']]
    for k in meta:assert(VID/(k+'.mp4')).is_file()
    template=(HERE/'review.template').read_text('utf-8')
    (HERE/'对照回放.html').write_text(template.replace('@@DATA@@',json.dumps(meta,ensure_ascii=False)),encoding='utf-8')
if __name__=='__main__':
    if 'export' in sys.argv:export()
    if 'page' in sys.argv:page()

