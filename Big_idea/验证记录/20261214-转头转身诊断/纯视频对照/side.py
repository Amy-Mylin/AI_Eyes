"""用旁观手机视频核对动作和对时。这里不读取任何眼镜算法的输出或旧对时数据。"""
from inputs import *
import cv2 as cv
from scipy.ndimage import gaussian_filter1d as gf
cv.setNumThreads(2)
# 侧拍中佩戴者的头部位置，A 由侧拍逐段目测，其他三段用已有画面关键点。
def centers(name):
    if name=='A':
        return np.array([[0,1090,65],[5,978,109],[10,942,90],[15,755,100],[19,662,102],[22,617,85],[25,548,83],[30,398,62],[35,328,67],[40,354,67],[45,380,55],[52,424,53],[58,393,50],[61,416,43],[66,750,45],[69,843,75],[72,843,68],[75,827,60],[77,818,75],[81,807,82]])
    if name=='B3':
        rows=[json.loads(x) for x in (NOV/'sideB3.jsonl').read_bytes().splitlines()]
        return np.array([[x['time'],*cv.perspectiveTransform(np.float64([[x['points']['nose'][:2]]]),
                         np.linalg.inv(x['homography']))[0,0]] for x in rows if 'nose' in x['points']])
    rows=json.loads((DEC/('dev_side_pose.json' if name=='D' else 'holdout_side_pose.json')).read_bytes())
    return np.array([[x['t'],*x['pose'][0][:2]] for x in rows if x['pose'] is not None])

def show(name,seclist,cols=10,w=110,h=150):
    c=centers(name);cap=cv.VideoCapture(str(SIDES[name]));fps=cap.get(5)
    rows=[]
    for t in seclist:
        cap.set(1,round(t*fps));ok,im=cap.read()
        if not ok:continue
        cx,cy=[int(np.interp(t,c[:,0],v)) for v in c.T[1:]]
        sc=im.shape[1]/720
        x=int(np.clip(cx-w*sc//2,0,im.shape[1]-w*sc));y=int(max(0,cy-h*sc//3))
        im=cv.resize(im[y:y+round(h*sc),x:x+round(w*sc)],(w,h))
        cv.putText(im,'%g'%t,(2,h-6),0,.46,(0,235,255),1,cv.LINE_AA)
        rows.append(im)
    while len(rows)%cols:rows.append(np.zeros_like(rows[0]))
    cv.imwrite(str(CACHE/(name+'_heads.jpg')),np.vstack([np.hstack(rows[k:k+cols]) for k in range(0,len(rows),cols)]))
    cap.release()

def motions(name):
    cap=cv.VideoCapture(str(SIDES[name]));fps=cap.get(5)
    c=centers(name);num=0;mov=[]
    while True:
        ok,im=cap.read()
        if not ok:break
        num+=1
        if num%2!=1:continue
        now=(num-1)/fps
        if im.shape[1]!=720:im=cv.resize(im,(720,405),interpolation=cv.INTER_AREA)
        cur=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        if num>1:
            x,y=[int(np.interp(now,c[:,0],v)*720/cap.get(3)) for v in c.T[1:]]
            x=np.clip(x,22,697);y=np.clip(y,21,378)
            f=cv.calcOpticalFlowFarneback(prev[y-21:y+21,x-21:x+21],cur[y-21:y+21,x-21:x+21],None,.5,2,13,2,5,1.1,0)
            v=np.median(f[11:31,11:31],(0,1))
            # 扣去胸部附近的整体平移
            g=cv.calcOpticalFlowFarneback(prev[y+29:y+88,x-21:x+21],cur[y+29:y+88,x-21:x+21],None,.5,2,13,2,5,1.1,0)
            v2=np.median(g[9:-8,10:32],(0,1))
            mov.append([now-1/fps,*v,*v2])
        prev=cur
    cap.release()
    images,t,_,_=read(name)
    hp=[]
    for i,img in enumerate(images[:,0]):
        im=cv.resize(img,(160,120),interpolation=cv.INTER_AREA)
        if i and t[i]-t[i-1]<.12:
            f=cv.calcOpticalFlowFarneback(old,im,None,.5,3,17,3,5,1.2,0)
            hp.append([(t[i]+t[i-1])/2,*np.median(f[::3,::3],(0,1))])
        old=im
    np.savez(CACHE/(name+'_clock.npz'),phone=np.array(mov),ir=np.array(hp))
def peaks(name):
    from scipy.signal import find_peaks
    raw=np.load(CACHE/(name+'_clock.npz'));s=raw['phone'];v=raw['ir']
    # A 的末段人物离开人工头部框，用片头两次点头。头向下时画面向上，故取反号。
    g=np.arange(0,9 if name=='A' else s[-1,0],.05)
    a=gf(np.interp(g,s[:,0],s[:,2]-s[:,4]),2)
    offsets=np.arange(-5,min(66,v[-1,0]-s[-1,0]+20),.025)
    def score(d):
        b=gf(np.interp(g+d,v[:,0],v[:,2],left=0,right=0),2)
        return np.corrcoef(a,-b)[0,1] if np.std(b)>1e-8 else 0.
    z=np.array([score(d) for d in offsets])
    best=[(round(float(offsets[i]),3),round(float(z[i]),3))
          for i in sorted(find_peaks(z,distance=24)[0],key=lambda i:-z[i])[:3]]
    print(name,best,flush=True)
    return best
if __name__=='__main__':
    results={}
    for n in sys.argv[1:] or ['B3','D','V','A']:
        motions(n);results[n]=peaks(n)
    if len(results)==4:(OUT/'sync.json').write_text(json.dumps(results,indent=1))
