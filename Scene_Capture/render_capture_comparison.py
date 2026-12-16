"""导出本轮实测模型的同视角比较；视频明确标为离线渲染。"""
import argparse,importlib.util,json,time,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

p=argparse.ArgumentParser();p.add_argument('capture');a=p.parse_args();base=Path(a.capture);work=base/'reconstruction'
spec=importlib.util.spec_from_file_location('capture_model',work/'model_renderer.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
out=base/'comparison';out.mkdir(exist_ok=True)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
def plate(images,titles,foot):
    w,h=images[0].size;im=Image.new('RGB',(w*len(images),h+78),'#f4f3ef');d=ImageDraw.Draw(im)
    for j,(img,title) in enumerate(zip(images,titles)):
        im.paste(img,(j*w,34));d.text((j*w+10,5),title,font=font,fill='#172d27')
    d.text((10,h+41),foot,font=font,fill='#172d27');return im
stats=[]
for evalfile in sorted((work/'fit/eval_2100').glob('*.png')):
    name=evalfile.name;pose=r.metadata['views'][name];R=np.array(pose['R']);C=np.array(pose['C'])
    gt=Image.open(base/'rgb'/name).convert('RGB');gs=Image.open(evalfile).convert('RGB')
    start=time.perf_counter();pc=r.cloud_image(R,C,640,480);ms=(time.perf_counter()-start)*1000
    plate([gt,pc,gs],['本轮彩色实拍','真实深度拼接点云','本轮高斯重建'],f'{name} · 同源视角对照；此帧仅从高斯外观训练留出，参与轨迹估计').save(out/(evalfile.stem+'.jpg'))
    stats.append({'frame':name,'cloud_ms':ms})
(out/'render_stats.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats),flush=True)
# 同一虚拟相机左右横移；速度是视频编码速率，不是实时渲染速度。
hero=stats[len(stats)//2]['frame'];pose=r.metadata['views'][hero];R=np.array(pose['R']);C=np.array(pose['C'])
depth=np.median(((r.xyz-C)@R.T)[:,2]);w,h=480,360
proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size','960x438','-framerate','10','-i','-','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'点云与高斯同轨迹对照.mp4')],stdin=subprocess.PIPE)
timings=[]
for i in range(50):
    eye=C+R[0]*depth*.025*np.sin(2*np.pi*i/49)
    start=time.perf_counter();pc=r.cloud_image(R,eye,w,h);mid=time.perf_counter();gs=r.splat_image(R,eye,w,h);end=time.perf_counter()
    frame=plate([pc,gs],['真实深度拼接点云','本轮训练的高斯模型'],'离线模型渲染 · 同一虚拟横移轨迹 · 非现场实时画面')
    proc.stdin.write(frame.tobytes());timings.append({'cloud_ms':(mid-start)*1000,'gaussian_ms':(end-mid)*1000})
    if i%10==0:print('render',i,flush=True)
proc.stdin.close()
if proc.wait():raise RuntimeError('视频编码失败')
(out/'trajectory.json').write_text(json.dumps({'hero':hero,'frames':50,'encoded_fps':10,'shift_amplitude_relative':.025,'render_times':timings},indent=2))
print('DONE',flush=True)
