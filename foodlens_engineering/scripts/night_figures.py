"""Plain editable SVG with live Chinese text and companion CSV. Python standard library."""
from pathlib import Path
import csv,math,sys
from html import escape
import xml.etree.ElementTree as ET

ink='#132D40'
fog='#506978'
blue='#196490'
warm='#AE542B'
teal='#097362'
grid='#CFDDE0'


def read(root,name):
    with (root/'tables'/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def svg(title,subtitle,number):
    global lines
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 690" width="1240" height="690">',
           f'<title>{escape(title)}</title>',
           '<style>text{font-family:"Microsoft YaHei","PingFang SC","Noto Sans CJK SC","Heiti SC",sans-serif;font-variant-numeric:tabular-nums}</style>',
           '<rect width="1240" height="690" fill="#F8FAF9"/>']
    label(54,44,'FOODLENS    /    VAL     '+number,16,teal,700)
    label(54,98,title,34,ink,700)
    label(54,138,subtitle,19,fog)
    line(54,163,1186,163,grid,1.4)


def label(x,y,t,size=18,c=ink,bold=400,anchor='start'):
    lines.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{c}" font-weight="{bold}" text-anchor="{anchor}">{escape(t)}</text>')


def line(x,y,z,v,c=ink,w=2):
    lines.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{z:.1f}" y2="{v:.1f}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')


def circle(x,y,r,c):
    lines.append(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" fill="{c}"/>')


def finish(root,name,rows):
    folder=root/'figures'
    folder.mkdir(exist_ok=True)
    p=folder/(name+'.svg')
    p.write_text('\n'.join(lines+['</svg>']),encoding='utf-8')
    ET.parse(p)
    with (folder/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def forest(root):
    svg('真实配对与随机重配的热量误差差值',
        '同组种子、相同训练图和曝光次数。负值表示真实配对误差更小，横线为配对重采样的 95% 区间。','01')
    used=[]
    for panel,(filename,metric,heading) in enumerate([('A_single.csv','kcal_MSE','单图热量 MSE 差值  /  kcal²'),
                  ('A_increments.csv','kcal_MAE','热量增量 MAE 差值  /  kcal')]):
        sel=[r for r in read(root,filename) if r['arm']=='D' and r['vs']=='C' and r['metric']==metric]
        used.extend(sel)
        x=54+panel*588
        color=[blue,teal][panel]
        label(x,206,heading,22,ink,700)
        label(x,238,['414 张验证图，按连续 10 张分块','239 对验证图，按 113 条链抽样'][panel],16,fog)
        limit=max(abs(float(r[k])) for r in sel for k in ['lo95','hi95'])
        scale=100 if not panel else .5
        maxv=math.ceil(limit/scale)*scale
        center=x+283
        def px(z):return center+z/maxv*238
        for v in [-maxv,-maxv/2,0,maxv/2,maxv]:
            line(px(v),264,px(v),561,'#879AA3' if v==0 else grid,1.6 if v==0 else 1)
            label(px(v),590,f'{v:g}',16,fog,400,'middle')
        for i,r in enumerate(sel):
            y=322+100*i
            val,lo,hi=[float(r[k]) for k in ['delta','lo95','hi95']]
            label(x+3,y-24,['第一组','第二组','追加组'][i],16,color,700)
            label(x+520,y-24,f'{val:+.2f}   [{lo:+.2f}, {hi:+.2f}]',17,ink,600,'end')
            line(px(lo),y,px(hi),y,color,4)
            for edge in (lo,hi):line(px(edge),y-7,px(edge),y+7,color,2)
            circle(px(val),y,7,color)
    line(54,617,1186,617,grid,1)
    label(54,653,'D − C     真实差值监督减去随机重配差值监督。每组 3 个种子，组内先平均预测。追加组为探索性复核。',17,fog)
    finish(root,'01_pairing',used)


def plates(root):
    svg('复杂餐盘的漏报、误报与热量误差',
        '按真实食材数做事后分组。只有预测数量达到 4.5 时，清单阈值才从 0.18 降到 0.16。','02')
    src=read(root,'B_metrics.csv')
    used=[r for r in src if r['arm'] in ('base','threshold') and r['metric'] in ['fn','fp','kcal_MAE'] and r['group']!='all']
    v={(r['group'],r['arm'],r['metric']):float(r['value']) for r in used}
    for x,c,t in [(54,blue,'原清单'),(202,warm,'降低阈值'),(375,teal,'两种清单共用总量')]:
        line(x,199,x+28,199,c,8)
        label(x+42,205,t,17,fog,600)
    for x,txt in [(54,'食材数 / 图数'),(234,'漏报  /  项'),(566,'误报  /  项'),(893,'热量 MAE  /  kcal')]:
        label(x,260,txt,20,ink,700)
    for j,(g,name,n) in enumerate([('1','1 种',78),('2-4','2–4 种',165),('5+','至少 5 种',171)]):
        y=320+j*103
        line(54,y-35,1186,y-35,grid,1)
        label(54,y+2,name,21,ink,700)
        label(54,y+31,f'{n} 张',17,fog)
        for k,x,lim in [('fn',234,450),('fp',566,450),('kcal_MAE',893,82)]:
            for t,arm in enumerate(['base','threshold']):
                a=v[g,arm,k]
                if k=='kcal_MAE' and t:continue
                cy=y+(12 if k=='kcal_MAE' else 27*t)
                col=teal if k=='kcal_MAE' else (warm if t else blue)
                width=210*a/lim
                lines.append(f'<rect x="{x}" y="{cy-7}" width="{width:.3f}" height="14" rx="1" fill="{col}"/>')
                label(x+width+12,cy+6,f'{a:.2f}' if k=='kcal_MAE' else f'{a:.0f}',17,col,600)
    line(54,602,1186,602,grid,1)
    label(54,644,'在至少 5 种食材的 171 张图上，少漏报 14 项，同时多误报 25 项。两份清单的五项整餐总量逐图相同。',18,ink,600)
    finish(root,'02_plates',used)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    forest(root)
    plates(root)
