"""Reproduce six report figures from saved FoodLens records (Python stdlib + TeX).

No inference, training, metric recomputation or resampling is performed.
Run from any directory: python -X utf8 docs/report/midterm/tools/plot_v2_results.py
Requires XeLaTeX with PGFPlots/TikZ and Poppler pdftoppm on PATH (or TEX_BIN).
PDF is vector; PNG is exported at 350 dpi for presentation use.
"""
from pathlib import Path
import argparse,csv,hashlib,json,os,re,shutil,subprocess

REPORT=Path(__file__).resolve().parents[1]
ROOT=REPORT.parents[2]
ARCHIVE=ROOT/'docs/experiments/midterm-20261202/evidence'
CAP=ARCHIVE/'03_Task1_Image_Captioning/artifacts/required-20261125-accelerated'
NUT=ARCHIVE/'04_Task2_Nutrition_Estimation/artifacts/required-20261125-accelerated'
S4=ARCHIVE/'05_Prompt_LoRA_Experiments/artifacts/prompt-lora-stage4/run-20261201T173528Z'
OUT=REPORT/'figures/quantitative'
BUILD=REPORT/'build/v2_figures'
SOURCES={}
def read(p):
    data=p.read_bytes(); SOURCES[str(p.relative_to(ROOT)).replace('\\','/')]=hashlib.sha256(data).hexdigest()
    return data.decode('utf-8-sig')
def load(p):return json.loads(read(p))
def table(p):return list(csv.DictReader(read(p).splitlines()))
def coords(vals):return ' '.join(f'({i},{v:.10f})' for i,v in enumerate(vals))
PRE=r'''\documentclass[tikz,border=7pt]{standalone}
\usepackage[UTF8,fontset=windows]{ctex}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{arrows.meta,positioning,calc}
\pgfplotsset{compat=1.18}
\definecolor{flblue}{HTML}{294E6B}
\definecolor{flteal}{HTML}{287D7D}
\definecolor{flamber}{HTML}{B8792E}
\definecolor{flred}{HTML}{B65050}
\pgfplotsset{every axis/.append style={font=\small,tick label style={font=\small},
 axis line style={gray!50},tick style={gray!50},ymajorgrids,grid style={gray!15},
 yticklabel style={/pgf/number format/fixed,/pgf/number format/precision=2},
 scaled ticks=false,legend style={font=\small,draw=none,fill=white},
 title style={font=\bfseries\small},label style={font=\small}}}
\begin{document}\begin{tikzpicture}
'''
POST='\n\\end{tikzpicture}\\end{document}\n'
def flow(lock):
    # Exclusion counts come from the final audit, checked against retained manifests.
    audit=read(ROOT/'docs/reviews/FOOD500_MANIFEST_FINAL_20261124.md')
    assert '126' in audit and '779' in audit
    sources=load(ARCHIVE/'02_Datasets/FoodLens/data/sources.json')
    official=sum(v['records'] for v in sources['food500_caption']['local_files'])
    retained=sum(v['captions'] for v in lock['splits'].values())
    assert official==24820 and retained==24689 and official-retained==126+5
    s=r'''\tikzset{box/.style={draw=flblue!55,fill=flblue!5,rounded corners=2pt,align=center,
 minimum height=1.15cm,text width=4.1cm,font=\small},arr/.style={-{Stealth[length=2mm]},thick,draw=flblue!70}}
\node[box] (raw) at (0,0) {官方标注快照\\24\,820条 Caption};
\node[box] (match) at (5.1,0) {样本身份与完整文本匹配\\含779条固定转写等价确认};
\node[box] (keep) at (10.2,0) {冻结派生清单\\24\,689条 / 24\,675图};
\node[box,fill=flamber!8,draw=flamber] (exc) at (5.1,-2.1) {排除5条缺图及126条训练记录\\跨原Train/Test冲突保留Test};
\draw[arr] (raw)--(match);\draw[arr] (match)--(keep);\draw[arr] (match)--(exc);
\node[box,text width=3.7cm] (train) at (1.1,-4.3) {Train：17\,758条\\17\,747张唯一图像};
\node[box,text width=3.7cm] (val) at (5.7,-4.3) {Validation：1\,993条\\1\,990张唯一图像};
\node[box,text width=3.7cm] (test) at (10.3,-4.3) {Test：4\,938条\\4\,938张唯一图像};
\coordinate (fork) at (10.2,-3.1);
\draw[arr] (keep.south)--(fork)-|(test.north);
\draw[arr] (fork)-|(val.north);\draw[arr] (fork)-|(train.north);
\node[font=\small,text=flblue,align=center] at (5.7,-5.5) {Train内按图片重复组、类别与seed42划分Validation；原始标注保留不改写};
'''
    return s
def caption(a,b):
    metrics=['BLEU-4','METEOR','ROUGE-L','CIDEr-D']
    panels=[]
    for j,m in enumerate(metrics):
        title=m+('（scorer原始尺度）' if j==3 else '（0--1）')
        panels.append(r'\nextgroupplot[title={'+title+r'},ymin=0,ymax='+str(max(a['scores'][m],b['scores'][m])*1.38)+r',xtick={0,1},xticklabels={A,B},nodes near coords,nodes near coords style={font=\scriptsize},point meta=y,every node near coord/.append style={/pgf/number format/fixed,/pgf/number format/precision=3}]'+
                      '\n'+r'\addplot[ybar,bar width=17pt,fill=flblue,draw=none] coordinates {(0,'+str(a['scores'][m])+')};\n'+
                      r'\addplot[ybar,bar width=17pt,fill=flteal,draw=none] coordinates {(1,'+str(b['scores'][m])+')};')
    rates=[100*d['truncated']/d['samples'] for d in (a,b)]
    panels.append(r'\nextgroupplot[title={达到长度上限（\%）},ymin=0,ymax=4.0,xtick={0,1},xticklabels={A,B},ylabel={比例（\%）},nodes near coords,nodes near coords style={font=\scriptsize},every node near coord/.append style={/pgf/number format/fixed,/pgf/number format/precision=3}]'+
                  '\n'+r'\addplot[ybar,bar width=17pt,fill=flblue,draw=none] coordinates {(0,'+str(rates[0])+')};\n'+
                  r'\addplot[ybar,bar width=17pt,fill=flteal,draw=none] coordinates {(1,'+str(rates[1])+')};')
    return r'\begin{groupplot}[group style={group size=3 by 2,horizontal sep=1.0cm,vertical sep=1.3cm},width=5.1cm,height=4.5cm,xmin=-.6,xmax=1.6]'+'\n'+'\n'.join(panels)+r'\end{groupplot}'
def names(ds):
    colors=['flamber','flblue','flteal'];s=r'''\begin{axis}[width=15.4cm,height=7cm,ymin=0,ymax=75,ylabel={名称识别（\%）},
 symbolic x coords={Precision,Recall,Micro-F1},xtick=data,ybar,bar width=17pt,
 enlarge x limits=.28,legend columns=3,legend style={at={(.5,1.05)},anchor=south,column sep=10pt},
 nodes near coords,nodes near coords style={font=\scriptsize},
 every node near coord/.append style={/pgf/number format/fixed,/pgf/number format/precision=1}]
'''
    for d,col in zip(ds,colors):
        s+=r'\addplot[fill='+col+r',draw=none] coordinates {'+' '.join(f'({lab},{100*d[k]:.8f})' for lab,k in [('Precision','name_micro_precision'),('Recall','name_micro_recall'),('Micro-F1','name_micro_f1')])+'};\n'
    return s+r'\legend{Hybrid V2,Original Qwen / P0,Existing LoRA / P0}\end{axis}'
def interaction(rows):
    s=r'''\begin{axis}[width=14.8cm,height=7cm,xmin=-.15,xmax=1.35,ymin=0,ymax=60,
 xtick={0,1},xticklabels={P0,P2},xlabel={固定推理指令},ylabel={Micro-F1（\%）},
 legend columns=3,legend style={at={(.5,1.10)},anchor=south,column sep=10pt},clip=false]
'''
    for i,(col,label,style) in enumerate([('flblue','M0 原始模型','mark=*'),('flteal','L0：P0训练','mark=square*'),('flamber','L1：P2训练','mark=triangle*,dashed')]):
        vals=[100*float(rows[2*i+j]['name_micro_f1']) for j in range(2)]
        s+=r'\addplot[thick,color='+col+','+style+'] coordinates {'+coords(vals)+'};\n'+r'\addlegendentry{'+label+'}\n'
        for j,v in enumerate(vals):
            offset={0:-11,1:-10,2:12}[i]
            s+=rf'\node[font=\scriptsize,text={col},anchor=west,yshift={offset}pt] at (axis cs:{j},{v}) {{{v:.3f}}};'+'\n'
    return s+r'\end{axis}'
def states(rows):
    labels=','.join(r'\shortstack{'+r['group']+':'+r['model']+'/'+('P2' if r['inference_prompt'].startswith('P2') else 'P0')+r'\\'+ '/'.join(r[k] for k in ('valid_empty','valid_nonempty','invalid'))+'}' for r in rows)
    s=r'''\begin{axis}[width=15.5cm,height=7cm,ymin=0,ymax=100,xmin=-.6,xmax=5.6,
 ylabel={全414例的比例（\%）},xtick={0,1,2,3,4,5},
 xticklabels={'''+labels+r'''},
 x tick label style={font=\small,align=center},ybar stacked,bar width=34pt,
 legend columns=3,legend style={at={(.5,1.05)},anchor=south,column sep=12pt}]
'''
    for key,col in [('valid_empty','flblue'),('valid_nonempty','flteal'),('invalid','flred')]:
        vals=[100*int(r[key])/int(r['samples']) for r in rows]
        s+=r'\addplot[fill='+col+',draw=none] coordinates {'+coords(vals)+'};\n'
    s+=r'\legend{合法空记录,合法非空记录,无效输出}'
    return s+r'\end{axis}'
def forest(ci):
    contrasts=['B-A','D-B','D-C','F-D','E-C','F-C']
    labels=['B-A：M0更换Prompt','D-B：固定P2的LoRA差','D-C：L0更换Prompt','F-D：固定P2更换训练Prompt','E-C：固定P0更换训练Prompt','F-C：完整新旧方案差']
    s=r'''\begin{axis}[width=11.7cm,height=7cm,xmin=-4,xmax=42,ymin=-.6,ymax=5.6,
 y dir=reverse,ytick={0,1,2,3,4,5},yticklabels={'''+','.join(labels)+r'''},
 y tick label style={font=\small},xlabel={Micro-F1差值（百分点）及95\%配对Bootstrap区间},
 xmajorgrids,ymajorgrids=false,clip=false]
\draw[dashed,gray] (axis cs:0,-.5)--(axis cs:0,5.5);
'''
    for i,c in enumerate(contrasts):
        r=next(r for r in ci if r['contrast']==c and r['metric']=='name_micro_f1')
        e,lo,hi=[100*float(r[k]) for k in ('estimate','ci95_low','ci95_high')]
        col='flteal' if lo>0 else 'flblue'
        s+=rf'\draw[very thick,{col}] (axis cs:{lo},{i})--(axis cs:{hi},{i});\addplot[only marks,mark=*,color={col}] coordinates {{({e},{i})}};'
        s+=rf'\node[font=\scriptsize,anchor=west,xshift=4pt] at (axis cs:{hi},{i}) {{{e:+.2f} [{lo:.2f}, {hi:.2f}]}};'+'\n'
    return s+r'\end{axis}'

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--tex-bin',type=Path);args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True);BUILD.mkdir(exist_ok=True,parents=True)
    lock=load(ARCHIVE/'02_Datasets/FoodLens/data/caption_data_lock.json')
    a,b=[load(CAP/f'caption-{f}/test_metrics.json') for f in ('a','b')]
    assert a['samples']==b['samples']==4938
    ds=[load(NUT/p) for p in ('hybrid-transfer/test_metrics.json','qwen-pair/original_metrics.json','qwen-lora/test_metrics.json')]
    assert all(d['samples']==506 for d in ds)
    rows=sorted(table(S4/'comparison414.csv'),key=lambda x:x['group'])
    assert [r['group'] for r in rows]==list('ABCDEF') and all(int(r['samples'])==414 for r in rows)
    assert all(sum(int(r[k]) for k in ('valid_empty','valid_nonempty','invalid'))==414 for r in rows)
    ci=table(S4/'bootstrap/paired_bootstrap.csv')
    figures={'food500_freeze':flow(lock),'caption_test':caption(a,b),'task2_names':names(ds),'prompt_interaction':interaction(rows),'prompt_states':states(rows),'prompt_contrasts':forest(ci)}
    tex_bin=args.tex_bin or (Path(os.environ['TEX_BIN']) if os.environ.get('TEX_BIN') else None)
    exe=str(tex_bin/('xelatex.exe' if os.name=='nt' else 'xelatex')) if tex_bin else shutil.which('xelatex')
    ppm=shutil.which('pdftoppm')
    if not exe or not ppm:raise SystemExit('XeLaTeX and pdftoppm are required.')
    for name,body in figures.items():
        tex=BUILD/f'{name}.tex';tex.write_text(PRE+body+POST,encoding='utf-8')
        result=subprocess.run([exe,'-interaction=nonstopmode','-halt-on-error',tex.name],cwd=BUILD,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (BUILD/f'{name}.build.txt').write_bytes(result.stdout)
        if result.returncode:raise RuntimeError(f'{name} failed; see {BUILD/name}.build.txt')
        shutil.copy2(BUILD/f'{name}.pdf',OUT/f'{name}.pdf')
        subprocess.run([ppm,'-png','-singlefile','-r','350',str(OUT/f'{name}.pdf'),str(OUT/name)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        print(f'Created {name}.pdf + 350dpi PNG',flush=True)
    (OUT/'source_manifest.json').write_text(json.dumps({'sources_sha256':SOURCES,'samples':{'caption_test':4938,'nutrition_test':506,'validation':414},'bootstrap':'Read saved percentile intervals; no new resampling','png_dpi':350},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
