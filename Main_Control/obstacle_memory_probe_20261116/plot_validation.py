"""绘制受控模拟的误差和期限门，保留假设与实拍精度的区别。"""
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(HERE/'.cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


def main():
    source=HERE/'results/final_noise'
    rows=list(csv.DictReader((source/'noise_trajectory.csv').open(encoding='utf8')))
    summary=json.loads((source/'noise_summary.json').read_text(encoding='utf8'))
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    stats=[]
    for age in [.5,1.,1.5,2.]:
        picked=[r for r in rows if float(r['age_s'])==age]
        errors=np.array([float(r['error_m']) for r in picked if r['error_m']])
        stats.append({'age_s':age,'rows':len(picked),'estimated':len(errors),
            'unknown':sum(r['state']=='unknown' for r in picked),
            'p50_m':float(np.median(errors)) if len(errors) else None,
            'p95_m':float(np.quantile(errors,.95)) if len(errors) else None,
            'max_m':float(errors.max()) if len(errors) else None,
            'actual_errors_exceed_30cm':int(np.count_nonzero(errors>.3))})
    for key,label in [('p50_m','中位误差'),('p95_m','P95误差')]:
        axes[0].plot([.5,1.],[s[key]*100 for s in stats[:2]],'o-',label=label)
    axes[0].axhline(30,color='gray',linestyle='--',label='开发上限30cm，非真实误差保证')
    axes[0].set_xlabel('距最后观测 / s',fontproperties=font)
    axes[0].set_ylabel('相机相对三维点误差 / cm',fontproperties=font)
    axes[0].legend(prop=font,fontsize=8)
    axes[0].set_title('假设噪声下的误差',fontproperties=font)
    for yaw in [0,45,90]:
        groups=[g for g in summary['groups'] if g['age_s']==1. and g['head_yaw_deg']==yaw]
        axes[1].plot([g['travel_m'] for g in groups],[g['error_p95_m']*100 for g in groups],
                     'o-',label=f'镜头转角{yaw}°')
    axes[1].set_xlabel('相机平移 / m',fontproperties=font)
    axes[1].set_ylabel('1秒时各组P95误差 / cm',fontproperties=font)
    axes[1].set_title('各组100次，采样有波动',fontproperties=font)
    axes[1].legend(prop=font)
    axes[2].bar([str(s['age_s']) for s in stats],[s['unknown']/s['rows']*100 for s in stats])
    axes[2].set_ylim(0,110)
    axes[2].set_xlabel('距最后观测 / s',fontproperties=font)
    axes[2].set_ylabel('返回未知 / %',fontproperties=font)
    axes[2].set_title('1.5秒开发期限门',fontproperties=font)
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('受控模拟4800次；噪声为开发假设，未测D435i或人体精度',fontproperties=font,fontsize=14)
    fig.savefig(source/'误差与退出门.png',dpi=150)
    (source/'aggregate_metrics.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(stats,ensure_ascii=False))


if __name__=='__main__':main()
