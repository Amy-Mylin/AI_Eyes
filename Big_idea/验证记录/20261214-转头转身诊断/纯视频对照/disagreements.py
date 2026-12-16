"""把旁观复核笔记同预测按片段编号合并。仅做结果展示，不参与算法。"""
from pathlib import Path
import csv,html,json
from retest import OUT,BASE
notes={
 'B3_03010':'黄标处换脚转向走廊。短窗只截到约 54°，低于原几何规则的 60°。看前后画面可见持续转到近直角。',
 'D_00740':'脚留在标记旁，头从一侧扫到另一侧。模型把肩髋转动估到约 110°。扩大观察范围后镜头朝向基本回到原处。',
 'D_02670':'眼镜第 40.63 到 41.16 秒缺图，覆盖窗口开头。两边都无法形成完整输入。保留缺测，不用之后的图猜这里发生了什么。',
 'D_03700':'人停在路中转头，侧拍里有人经过。模型估计肩髋转约 71°。跨更长时间看，镜头转过去又回摆。没有证据把误判归给路人。',
 'D_06600':'远端先转一部分，随后换脚调头。两秒内镜头净移约 20 厘米，未达到旧规则的 24 厘米。转动在片段前后持续。',
 'D_08750':'肩和脚转向楼梯一侧。镜头净移仅约 15 厘米，旧几何规则漏判。转过约 90° 后保持新方向。',
 'D_12040':'走近黄标再转弯，短窗内镜头只转约 42°。模型有身体转动线索。后段遇断帧，不能据此声称已经确认转后路线。',
 'V_02860':'双脚基本未动，头转向侧面。模型肩髋转角约 36°，刚过 35° 的门槛。扣掉头部转动弧线后平移范围较小。',
 'V_03350':'人站着大幅回看，肩部略跟随，脚下没有持续换向。镜头转幅很大，但补偿后的移动范围只有约 7 厘米。',
 'V_04870':'动作很慢，片中只能见到开始转动。到侧拍第 52 至 54 秒身体才明显转过去。沿用原来的整次动作标签，边界存在歧义。',
 'V_09590':'人由面向侧拍转向窗边，镜头净移约 20 厘米。肩髋估计约 37°，接近原阈值，前后画面支持持续转向。',
 'V_10195':'人在近端调头，短窗内镜头净移只有约 13 厘米。转动在窗口外延续，前后轨迹接近反向。',
 'V_10990':'经过黄标换方向，原窗口镜头转约 59.6°，差不到 1° 没过门槛。前后轨迹有明显折角。',
 'V_12410':'身体和脚转向窗边，同行者短时遮挡部分侧拍。模型只估到约 23° 肩髋变化。前后走向相差约 91°。',
 'A_01345':'慢走时侧看，之后仍沿原方向到黄标。模型估计肩髋转约 136°。转头持续较久，又叠加真实迈步，延长窗口也可能误报。'}
names={'H':'转头','B':'转身','N':'未转向','?':'缺测'}
def build():
    rows=list(csv.DictReader((OUT/'复测明细.csv').open(encoding='utf-8-sig')))
    orig=[r for r in rows if r['shift']=='0']
    late={r['tag']:r for r in rows if r['shift']=='1'}
    assert set(notes)=={r['tag'] for r in orig if int(r['case'])}
    info=[]
    for r in orig:
        tag=r['tag']
        row=dict(tag=tag,sec=int(tag.split('_')[1])/100,group=r['code'],note=notes.get(tag,''),bad=r['combined']!=r['truth'])
        for k in ('truth','g','r','combined','simple','fast','paired'):row[k]=names[r[k]]
        row['late']=names[late[tag]['combined']]
        for k in ('yaw','body','mid','wide','span'):
            row[k]='—' if not r[k] else ('%.0f cm'%(float(r[k])*100) if k=='span' else '%.1f°'%float(r[k]))
        info.append(row)
    data=sorted(info,key=lambda r:(not r['note'],not r['bad']))
    tmpl=(OUT.parent/'compare.template').read_text(encoding='utf8')
    (OUT/'逐段复查.html').write_text(tmpl.replace('@@DATA@@',json.dumps(data,ensure_ascii=False)),encoding='utf8')
    text=['# 15 段未取得一致结论的录像','',
          '片段链接打开两秒对照视频，左边是侧拍，右边是左眼红外。原标注保持不变。说明中的角度和位移是算法估算值。侧拍用来判断动作，不能提供精确的身体转角。','',
          '| 录像与侧拍秒数 | 侧拍标注 | 双目 | ReViV | 组合 | 画面复核及误差线索 |',
          '| --- | --- | --- | --- | --- | --- |']
    for r in info:
        if r['note']:
            text.append('| [{group} {sec:.2f}](../结果/clips/{tag}.mp4) | {truth} | {g} | {r} | {combined} | {note} |'.format(**r))
    (OUT/'分歧逐段分析.md').write_text('\n'.join(text)+'\n',encoding='utf8')
if __name__=='__main__':build()
