"""Render editable Chinese SVGs and 16:9 PNGs from the exported CSVs. No models."""
import argparse
import csv
from pathlib import Path
import os
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import FancyBboxPatch

INK, GRAY, LIGHT, GREEN, BLUE, ORANGE, ROSE = '#142f40','#53697a','#dce5e9','#00796e','#3267a5','#b85a1c','#b4435f'
COLORS = [GRAY,BLUE,'#8670b6','#ad6525',GREEN,ROSE,'#6341a0']
FONT=Path(os.getenv('FOODLENS_FONT_DIR','/tmp/foodlens-loop-20261223'))
for f in FONT.glob('NotoSansCJKsc-*.otf'):
    fm.fontManager.addfont(f)
available={f.name for f in fm.fontManager.ttflist}
family=next((f for f in ['Noto Sans CJK SC','Microsoft YaHei','Source Han Sans SC','PingFang SC','SimHei'] if f in available),None)
if not family:
    raise RuntimeError('Install a CJK font or point FOODLENS_FONT_DIR at NotoSansCJKsc-Regular.otf and Bold.otf folder')
mpl.rcParams.update({'font.family': family,'svg.fonttype':'none','svg.hashsalt':'foodlens',
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'axes.unicode_minus':False,'text.color':INK,'axes.labelcolor':GRAY,'xtick.color':GRAY,
    'ytick.color':INK,'axes.titlecolor':INK,'font.size':13,'axes.titleweight':'bold',
    'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':7,'ytick.major.pad':9})


def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def page(n, label, title, note):
    fig=plt.figure(figsize=(16,9),facecolor='white')
    fig.text(.052,.924,f'FOODLENS   /   任务二补充实验      {n:02}     {label}',color=GREEN,fontsize=14,weight='bold')
    fig.text(.052,.829,title,fontsize=27,weight='bold')
    fig.text(.052,.052,note,fontsize=12.4,color=GRAY)
    fig.add_artist(plt.Line2D([.052,.95],[.106,.106],transform=fig.transFigure,color=LIGHT,lw=1))
    return fig


def save(fig,out,name):
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/(name+'.png'),dpi=150)
    path=out/(name+'.svg')
    fig.savefig(path,metadata={'Date':None})
    txt=path.read_text(encoding='utf8')
    txt=txt.replace(f"'{family}'",f"'{family}', 'Microsoft YaHei', 'PingFang SC', sans-serif")
    path.write_text(txt,encoding='utf8')
    plt.close(fig)


def axes_style(ax,title):
    ax.set_title(title,loc='left',fontsize=16,pad=17)
    ax.set_axisbelow(True)
    ax.grid(axis='x',lw=.9,color=LIGHT)


def forest(fig,coords,labels,data,metric,ci,heading,factor,highlight):
    ax=fig.add_axes(coords)
    axes_style(ax,heading)
    yy=np.arange(len(data))[::-1]
    ax.set_yticks(yy,labels if labels is not None else [])
    ax.tick_params(labelsize=13)
    ax.axvline(0,color=GRAY,lw=1,ls='--')
    vals=[]
    for (a,b) in data:
        row=ci[a,b,metric]
        vals.append([float(row[k])*factor for k in ('delta','lo95','hi95')])
    lo=min(0,min(v[1] for v in vals))
    hi=max(0,max(v[2] for v in vals))
    span=hi-lo
    for j,((d,l,h),y) in enumerate(zip(vals,yy)):
        col=GREEN if j in highlight else BLUE
        if j in highlight:
            ax.axhspan(y-.42,y+.42,color='#edf8f5',zorder=-3)
        ax.plot([l,h],[y,y],lw=2.6,color=col,solid_capstyle='round')
        ax.scatter([d],[y],s=90,color=col,edgecolor='white',zorder=4)
        ax.text(hi+.065*span,y,f'{d:+.2f}',ha='left',va='center',color=col,fontsize=13,weight='bold')
    ax.set_xlim(lo-.06*span,hi+.27*span)
    ax.set_ylim(-.55,len(yy)-.45)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    ax.set_xticks([v for v in ax.get_xticks() if lo-.05*span<=v<=hi+.03*span])


def main(root):
    out=root/'figures'
    results={r['arm']:r for r in rows(root/'metrics/results.csv')}
    ci={(r['arm'],r['vs'],r['metric']):r for r in rows(root/'metrics/bootstrap.csv')}
    costs=rows(root/'inventory/systems.csv')
    def val(key,col):
        return float(results[key][col])

    fig=page(1,'视觉分支','只用四视角 PortionNet，食材识别仍有竞争力',
        '414 张验证图  ·  整餐输出固定  ·  纯视觉仅用 0.18 阈值，允许空清单  ·  完整规则还包括数量保底、五路投票和克重修正')
    labels=['V1   4×4  MealHead','V2   8×8  MealHead','V3   两视角 PortionNet','V4   四视角 PortionNet',
            'V1 + V2','V3 + V4','V1 + V2 + V3 + V4']
    y=np.arange(7)[::-1]
    for j,(metric,title,factor) in enumerate([('name_micro_f1','食材 Micro F1  /  %    ↑',100),('weight_union_mae','食材并集 MAE  /  g    ↓',1)]):
        ax=fig.add_axes([.235+.385*j,.2,.322,.492])
        axes_style(ax,title)
        ax.set_yticks(y,labels if j==0 else [])
        ax.set_ylim(-.55,6.6)
        ax.axhspan(2.55,3.45,color='#e7f5f2',zorder=-3)
        a,b=([val(f'A{i}_{m}',metric)*factor for i in (1,2,3,4,5,6,11)] for m in ('pure','system'))
        ax.hlines(y,a,b,color='#afbdc7',lw=3)
        for vals,col,marker,label in [(a,BLUE,'o','纯视觉'),(b,ORANGE,'D','完整规则')]:
            ax.scatter(vals,y,s=100,c=col,marker=marker,label=label,edgecolor='white',zorder=4)
        for yy,r in zip(y,a):
            ax.text(r,yy+.195,f'{r:.2f}',color=BLUE,ha='center',fontsize=11)
        ax.margins(x=.14)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        if j==0:
            fig.legend(*ax.get_legend_handles_labels(),loc='center right',bbox_to_anchor=(.949,.852),frameon=False,ncol=2)
    save(fig,out,'01_visual')

    fig=page(2,'生成辅助','克重中位数带来的改善，比类别投票更一致',
        '点为相对同一视觉网络关闭辅助时的差值。横线为 95% 配对区间。仅投票也会改变筛选及克重缩减，两个环节的收益不能直接相加。')
    pairs=[(name+'_'+k,name+'_C0') for name in ['Full','V4'] for k in ['C1','C2','C3']]
    labels=[name+'   /   '+k for name in ['四路','仅 V4'] for k in ['仅投票','仅克重','两项都开']]
    forest(fig,[.205,.19,.336,.515],labels,pairs,'name_micro_f1',ci,'Micro F1 差值  /  百分点    ↑',100,[1,4])
    forest(fig,[.6,.19,.344,.515],None,pairs,'weight_union_mae',ci,'并集 MAE 差值  /  g    ↓',1,[1,4])
    save(fig,out,'02_generators')

    fig=page(3,'迁移训练','逐轮自由生成，按三个目标种子分别观察收敛',
        '每个点都使用全部 414 张验证图。实心圆标明各曲线按原四级规则选中的最佳轮。连续 5 轮未改善即停止，曲线不向后填充。')
    if (root/'transfer/curves.csv').exists():
        curves=rows(root/'transfer/curves.csv')
        for j,seed in enumerate(['42','2027','3407']):
            ax=fig.add_axes([.074+.307*j,.212,.267,.428])
            axes_style(ax,'种子  '+seed)
            ax.grid(axis='y',color=LIGHT,lw=.85)
            ax.set_ylim(min(float(r['f1'])*100 for r in curves)-1,max(float(r['f1'])*100 for r in curves)+1)
            for i in [0,1,2,3,4,5]:
                group=[r for r in curves if r['arm']==f'T{i}' and r['seed']==seed]
                x=[int(r['epoch']) for r in group]
                y=[float(r['f1'])*100 for r in group]
                ix=next(k for k,r in enumerate(group) if int(r['selected']))
                ax.plot(x,y,color=COLORS[i],label=['T0  原结构','T1  随机编解码','T2  视觉端','T3  解码器','T4  完整','T5  ImageNet'][i],
                        lw=2.4 if i in (1,4) else 1.4,alpha=1 if i in (1,4) else .8)
                ax.scatter(x[ix],y[ix],s=50,zorder=5,c=COLORS[i],edgecolor='white')
            ax.set_xlabel('训练轮次')
            ax.set_xlim(0,29)
            ax.set_xticks([1,5,10,15,20,25])
            if j==0:
                ax.set_ylabel('验证 Micro F1  /  %')
                fig.legend(*ax.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.50,.755),ncol=6,
                           frameon=False,fontsize=13,columnspacing=1.6)
        save(fig,out,'03_curves')
    else:
        plt.close(fig)
    if ('T4_mean','T1_mean','name_micro_f1') in ci:
        fig=page(4,'迁移收益','同结构比较，区分预训练参数和新增编码器的贡献',
           '每行均为前者减后者。先按同一组图片索引重算每个种子的指标，再平均差值。区间反映验证样本的波动，未涵盖重训不确定性。')
        pairs=[(f'T{i}_mean',f'T{j}_mean') for i,j in [(1,0),(2,1),(3,1),(4,2),(4,1),(4,0),(1,5),(4,5)]]
        labels=['T1 − T0   新增编码器','T2 − T1   迁移视觉端','T3 − T1   迁移解码器','T4 − T2   再迁移解码器',
                'T4 − T1   完整迁移','T4 − T0   总体变化','T1 − T5   仅换卷积','T4 − T5   全部来源']
        forest(fig,[.218,.195,.34,.535],labels,pairs,'name_micro_f1',ci,'Micro F1 差值  /  百分点    ↑',100,[4,5])
        forest(fig,[.604,.195,.34,.535],None,pairs,'weight_union_mae',ci,'并集 MAE 差值  /  g    ↓',1,[4,5])
        save(fig,out,'04_transfer')

    fig=page(5,'系统复杂度','S3 保留两类预测头，每张图省去五次生成',
        '参数量按项目实际加载方式去重，含未调用的文本塔。S4 三行分别用一对模型，123 只需 SigLIP2。权重规模不能直接换算成时延或显存。')
    positions=[.145,.46,.61,.783]
    widths=[.26,.105,.115,.16]
    for j,(field,title,fac) in enumerate([('full_parameters','装载参数  /  十亿',1e-9),('heads','任务头数',1),
                                            ('encoder_views_min','编码视图数',1),('f1','食材 F1  /  %',100)]):
        ax=fig.add_axes([positions[j],.173,widths[j],.545])
        axes_style(ax,title)
        ax.grid(False)
        ax.set_yticks([]);ax.set_xticks([])
        xx=[float(r[field])*fac if field!='f1' else val(r['system'],'name_micro_f1')*fac for r in costs]
        top=max(xx)
        ax.set_xlim(0,1.26*top if j==0 else 1)
        ax.set_ylim(-.5,len(costs)-.5)
        for i,(r,x) in enumerate(zip(costs,xx)):
            y=len(costs)-i-1
            col=GREEN if r['system']=='S3' else (ORANGE if i==0 else BLUE)
            if i==3:
                ax.axhspan(2.53,3.47,color='#ebf7f4')
            if j==0:
                ax.barh(y,x,height=.45,color=col)
                ax.text(-.27,y,r['system'].replace('_',' · '),va='center',ha='right',weight='bold',fontsize=14)
                ax.text(x+.1,y,f'{x:.2f}',va='center',ha='left',color=col,weight='bold')
            else:
                ax.text(.38,y,f'{x:.2f}' if j==3 else f'{int(x)}',ha='center',va='center',fontsize=16,color=col,weight='bold')
    save(fig,out,'05_cost')

    fig=page(6,'推荐结构','一张 RGB 图片，两条独立的预测路径',
        'V4 负责清单，QuantityNet 负责总量。两条路径共享图像特征。总量训练用相邻增量监督，实际推理只读一张图，不需要配对图或食材标签。')
    ax=fig.add_axes([.043,.137,.917,.628])
    ax.axis('off')
    def node(x,y,w,h,title,subtitle,color,fill):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.009,rounding_size=.02',
            facecolor=fill,edgecolor=color,lw=1.25))
        ax.text(x+w/2,y+h*.66,title,fontsize=16,ha='center',va='center',weight='bold',color=color)
        ax.text(x+w/2,y+h*.29,subtitle,fontsize=12.2,ha='center',va='center',color=INK,linespacing=1.45)
    def arrow(x,y,x2,y2):
        ax.annotate('',(x2,y2),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.8,color=GRAY,mutation_scale=16))
    node(.018,.354,.132,.253,'单张 RGB','原图与裁剪\n镜像与旋转',INK,'#f4f7f9')
    node(.204,.325,.25,.31,'共享视觉特征','DINOv2 与 SigLIP2\n全局向量及 8×8 网格',BLUE,'#eef5fc')
    node(.526,.576,.218,.294,'PortionNet × 3','四视角 · 训练集 151 类\n名称、数量和食材克重',GREEN,'#eaf7f3')
    node(.526,.093,.218,.294,'QuantityNet × 3','前两视角 · 差值监督\n重量、热量和三大营养素',ORANGE,'#fff5eb')
    node(.815,.325,.165,.31,'完整 JSON','合并两路预测\n校验字段和数值',INK,'#f4f7f9')
    arrow(.159,.48,.193,.48)
    for yy in [.725,.24]:
        arrow(.463,.48,.515,yy)
        arrow(.753,yy,.804,.48)
    save(fig,out,'06_architecture')

    fig=page(7,'系统表现','删去旧分支后，S3 的验证结果接近原系统',
        '相对 S0 的差值及 95% 配对区间。S4 均值对应三对独立双头系统的算术平均。区间包含零不代表等效，未预设非劣效界值。')
    pairs=[(k,'S0') for k in ['S1','S2','S3','S4_mean','S4_42','S4_123','S4_777']]
    labels=['S1   无生成','S2   仅 V4 选材','S3   双头融合','S4   单对均值','S4   ·   42','S4   ·   123','S4   ·   777']
    for j,(metric,name,mul) in enumerate([('name_micro_f1','Micro F1  /  百分点  ↑',100),
            ('weight_union_mae','并集 MAE  /  g  ↓',1),('kcal_mae','热量 MAE  /  kcal  ↓',1)]):
        forest(fig,[.174+.27*j,.19,.234,.536],labels if j==0 else None,pairs,metric,ci,name,mul,[2])
    save(fig,out,'07_systems')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    main(p.parse_args().root)
