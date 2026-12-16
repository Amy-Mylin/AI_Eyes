"""ReViV 官方 256 版离线推断。读取原红外左图，复用作者的分词、采样、解码和统计量。"""
from inputs import *
import types
from importlib.machinery import ModuleSpec
import gc,time
# Windows 缺 Linux 资源上限模块，实验不启用训练日志。两者仅在训练入口使用。
for key in ('resource','wandb'):
    mod=types.ModuleType(key)
    mod.__spec__=ModuleSpec(key,None)
    if key=='wandb':mod.AlertLevel=None
    sys.modules[key]=mod
repo=CACHE/'revsrc/reviv4d-main'
sys.path.insert(0,str(repo))
os.chdir(repo)
import torch
import cv2 as cv
import demo_infer as rv
torch.set_num_threads(7)
torch.manual_seed(0)
cv.setNumThreads(2)
check=CACHE/'models/reviv_500b'
rv.plotting_utils.DATA_ROOT=str(check/'norm_stats')
inter=CACHE/'tokens'
inter.mkdir(exist_ok=True)
pred=OUT/'reviv'
pred.mkdir(exist_ok=True)
samples=json.loads((OUT/'windows.json').read_bytes())
if 'quick' in sys.argv:samples=samples[:2]
now=time.perf_counter()
def log(*a):print(round(time.perf_counter()-now,1),*a,flush=True)

def clips():
    prev=None
    for name,code,h in samples:
        if code!=prev:images,t,_,_=read(code);prev=code
        target=h+np.arange(16)/8
        ids=np.argmin(np.abs(t[:,None]-target),axis=0)
        if max(abs(t[ids]-target))>.050 or min(np.diff(ids))<1:
            log(name,'断档，跳过');continue
        # 按源帧时间取样，保留原 4:3 的宽高比，缩放后居中裁剪，不经过有损压缩。
        a=np.stack([cv.resize(x,(341,256),interpolation=cv.INTER_AREA)[:,42:298] for x in images[ids,0]])
        yield name,np.repeat(a[None,:,:,:,None],3,axis=-1)

@torch.inference_mode()
def encode():
    encoder=rv.CausalVideoTokenizer(checkpoint_enc=str(CACHE/'models/encoder.jit'),device=rv.DEVICE)
    for j,(name,clip) in enumerate(clips()):
        file=inter/(name+'.npy')
        if file.exists():continue
        tokens=encoder(clip,temporal_window=16)
        tokens=np.asarray(tokens,dtype=np.int64).reshape(1,5120)
        assert tokens.max()>tokens.min()
        np.save(file,tokens)
        if j%10==0:log('encode',j,name,tokens.shape)
    del encoder;gc.collect();torch.cuda.empty_cache()

def compact_attention(model):
    # 只改变注意力的计算顺序。额外零键值保留 softmax1 的分母。小输入上和库函数作数值对照。
    import torch.nn.functional as F
    from reviv.models.reviv_utils import Attention,NormAttention
    def sdpa(m,x,mask=None):
        B,N,C=x.shape
        q,k,v=m.qkv(x).reshape(B,N,3,m.num_heads,C//m.num_heads).permute(2,0,3,1,4).unbind()
        if hasattr(m,'q_norm'):q,k=m.q_norm(q),m.k_norm(k)
        if mask is not None and not mask.any():mask=None
        if m.allow_zero_attn:
            k=F.pad(k,(0,0,0,1));v=F.pad(v,(0,0,0,1))
            if mask is not None:mask=F.pad(mask,(0,1),value=False)
        allow=None if mask is None else ~mask.unsqueeze(1)
        out=F.scaled_dot_product_attention(q.to(v.dtype),k.to(v.dtype),v,attn_mask=allow,scale=m.scale)
        return m.proj_drop(m.proj(out.transpose(1,2).reshape(B,N,C)))
    count=0
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m,(Attention,NormAttention)):
                x=torch.randn(1,56,m.qkv.in_features)
                mask=torch.zeros(1,1,56,dtype=torch.bool);mask[...,44:]=True
                for k in (None,mask):
                    torch.testing.assert_close(m(x,k),sdpa(m,x,k),rtol=.0001,atol=.0001)
                m.forward=types.MethodType(sdpa,m);count+=1
    log('SDPA verified',count)
    assert count>0

def generate():
    text=rv.Tokenizer.from_file('reviv/utils/tokenizer/trained/text_tokenizer_reviv_wordpiece_30k.json')
    # 分阶段装入权重，降低显存峰值。
    rv.DEVICE='cpu'
    model,domains=rv.load_main_model(str(check/'reviv_main.pth'))
    assert rv.select_pathway(domains)=='256'
    compact_attention(model)
    rv.DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
    model=model.to(rv.DEVICE,dtype=torch.bfloat16 if rv.DEVICE=='cuda' else torch.float32)
    sampler=rv.GenerationSampler(model);pw=rv.PATHWAYS['256']
    for j,(name,clip) in enumerate(clips()):
        tensors={'tok_rgb':torch.from_numpy(np.load(inter/(name+'.npy'))),'rgb@256':torch.from_numpy(clip).float().div(255).mul(2).sub(1)}
        for key in ('tok_cam','tok_body'):
            file=inter/(name+'_'+key+'.npy')
            if file.exists():continue
            size=pw['target_tokens'][key]
            sample=rv.build_sample(tensors,key,size,text)
            sched=rv.build_schedule(pw['cond_domains'],key,size)
            with torch.no_grad(),rv.generation_context('bf16'):
                result=sampler.generate(sample,sched,text_tokenizer=text,verbose=False,seed=0,top_p=.8,top_k=0.)
            tokens=result[key]['tensor'].detach().cpu().numpy()
            np.save(file,tokens)
            del sample,result
        if j%5==0:log('generate',j,name,'MiB',round(torch.cuda.max_memory_allocated()/1048576))
    del model,sampler;gc.collect();torch.cuda.empty_cache()

def decode():
    for key in ('tok_cam','tok_body'):
        tokenizer=rv.load_motion_tokenizer(str(check/('reviv_'+key+'.pth')))
        log('loaded',key)
        for j,(name,code,h) in enumerate(samples):
            path=inter/(name+'_'+key+'.npy')
            if not path.exists():continue
            tokens=torch.from_numpy(np.load(path)).to(rv.DEVICE)
            fn=getattr(rv.plotting_utils,'decode_'+key)
            with torch.no_grad():
                fn(name+'.npz',{key:{'tensor':tokens}},{key:tokenizer},output_dir=str(pred))
        del tokenizer;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    log('device',torch.__version__,rv.DEVICE)
    if 'encode' in sys.argv:encode()
    if 'generate' in sys.argv:generate()
    if 'decode' in sys.argv:decode()
    if 'check' in sys.argv:
        for key in ('tok_cam','tok_body'):
            model=rv.load_motion_tokenizer(str(check/('reviv_'+key+'.pth')))
            log(key,'weights ok');del model
    log('done')
