"""按旁观视频时间预先列出待复核的两秒片段。编码与判定只收到编号和相机秒数。"""
from inputs import *
# 用手机视频头部相对胸部的竖向光流，与左眼光流反相关。按 0.05 s 取整。
CLOCK={'B3':1.15,'D':14.15,'V':1.95,'A':53.60}
# H 表示以转头为主，脚下未换向。B 表示身体换向，可与头先转同时出现。N 是对照。
EVENTS={
'B3':{'H':[17.9,23.4,36.2],'B':[30.1,42.6,59.4,76.4,87.5,99.8],'N':[12.3,20.5,33.4,51,64,83,108]},
'D':{'H':[5,7.4,23.6,26.7,34.1,37,73.6,75.8],'B':[49.3,66,87.5,120.4,129.3],'N':[19.3,31,45,54,58,82,93]},
'V':{'H':[28.6,33.5,40.15],'B':[48.7,66.1,95.9,101.95,109.9,117.6,124.1,129.45],'N':[19.7,24,58,75,80,85,91]},
'A':{'H':[10,13.45,18.45],'B':[22.1,41],'N':[2,27.3,31,36,46,60,63.5]}}
# 互不重叠的行走窗口。A 没有同条件地面标定，不作角度真值。
WALK={
'B3':[17.4,19.4,21.4,23.4,25.4,32.9,34.9,36.9,38.9,47.5,49.5,51.5,53.5,80.5,82.5,91.35,93.35,95.35,97.35,106.25,108.25,110.25],
'D':[22.9,25,41.1,52.5,54.55,56.6,71,73.1,75.2,77.3,90.7,92.75],
'V':[18.4,20.6,41.45,54.65,56.7,58.75,60.8,74.25,76.3,85.1]}
def tasks():
    for code in CLOCK:
        start=sorted(set(sum(EVENTS[code].values(),[])+WALK.get(code,[])))
        for s in start:
            yield code,s,round(s+CLOCK[code],3)
def identity(code,s):return f'{code}_{round(s*100):05d}'
if __name__=='__main__':
    for c in CLOCK:
        for row in [sum(EVENTS[c].values(),[]),WALK.get(c,[])]:
            if row:assert min(np.diff(sorted(row)))>=1.999
        im,t,_,_=read(c)
        for name,s,h in tasks():
            if name==c:
                assert h+2<=t[-1]
                if np.diff(t[(t>h-.08)&(t<h+2.08)]).max()>.125:print('红外断档',name,s)
        print(c,len([1 for name,s,h in tasks() if name==c]))
    rows=[[identity(c,s),c,h]for c,s,h in tasks()]
    (OUT/'windows.json').write_text(json.dumps(rows))

