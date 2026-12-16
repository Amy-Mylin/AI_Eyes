"""将原生库放在子进程中。中断帧保留无输出，下一帧重新建立参考。"""
from inputs import CACHE,OUT,read,HERE
import sys,subprocess,json
import numpy as np

def worker(name,first):
    from motion import viso
    s,t,K,b=read(name)
    file=CACHE/f'{name}_pending.csv'
    with file.open('a',buffering=1) as f:
        for i,res in enumerate(viso(s[first:],t[first:],K,b),first):
            if res is not None:
                R,p,n=res
                if not np.isfinite(R).all() or not np.isfinite(p).all() or np.linalg.norm(p)>2*(t[i]-t[i-1]) or np.trace(R)<2.5:res=None
            if res is None:R,p,n=np.eye(3),np.zeros(3),0
            f.write(','.join('%.10g'%v for v in [t[i],n,*p,*R.ravel()])+'\n')
def run(name):
    _,t,_,_=read(name)
    file=CACHE/f'{name}_pending.csv'
    file.write_text('')
    interruptions=[]
    while True:
        k=len(file.read_bytes().splitlines())
        if k>=len(t):break
        child=subprocess.run([sys.executable,'-B',__file__,name,str(k)],capture_output=True)
        if not child.returncode:break
        assert child.returncode&0xffffffff in (0x80000001,0xc00000fd,0xc0000005) or b'stack overflow' in child.stderr,child.stderr[-350:]
        idx=len(file.read_bytes().splitlines())
        interruptions.append([idx,float(t[idx]),child.returncode])
        print(name,interruptions[-1],flush=True)
        assert len(interruptions)<30
        with file.open('a') as f:
            f.write(','.join('%.10g'%v for v in [t[idx],0,0,0,0,*np.eye(3).ravel()])+'\n')
    a=np.loadtxt(file,delimiter=',')
    assert np.allclose(t,a[:,0])
    np.savetxt(OUT/f'{name}_viso.csv',a,fmt='%.10g',delimiter=',',header='seconds,support,dx,dy,dz,'+','.join('r'+str(k) for k in range(9)),comments='')
    (OUT/f'{name}_interruptions.json').write_text(json.dumps(interruptions))
    print(name,len(a),sum(a[:,1]>0),flush=True)
if __name__=='__main__':
    if len(sys.argv)==3:worker(sys.argv[1],int(sys.argv[2]))
    else:run(sys.argv[1])
