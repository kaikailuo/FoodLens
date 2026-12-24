"""只将本项目 FoodLens.md 的摘要与正文转为 XeLaTeX，在 build 目录生成 abstract.tex 和 body.tex。"""
from pathlib import Path as P
import re
b=P(__file__).resolve().parent
output = b.parent / 'build'
output.mkdir(exist_ok=True)
raw=(b.parent/'FoodLens.md').read_text('utf-8-sig').split('## 摘要')[1].strip()
def inline(s):
 def esc(t):
  t=t.replace('%',r'\%').replace('_',r'\_').replace('−','$-$').replace('²','$^2$').replace('×',r'$\times$')
  t=re.sub(r'\*\*(.+?)\*\*',r'\\textbf{\1}',t)
  t=re.sub(r'\[(.+?)\]\((evidence/.+?)\)',r'\\textcolor{BUPTBlue}{\1}',t)
  t=re.sub(r'(表|图) (\d+)(?![a-zA-Z0-9])',lambda m:m[1]+r'~\ref{'+('t' if m[1]=='表' else 'f')+m[2]+'}',t)
  return t
 return ''.join(x if x.startswith('$') else esc(x) for x in re.split(r'(\$.*?\$)',s))
a=[];body=[];q=a
for p in raw.split('\n\n'):
 p=p.strip()
 if not p:continue
 if p=='## 参考文献':
  q.append(r'\clearpage\section*{参考文献}\phantomsection\addcontentsline{toc}{section}{参考文献}\normalsize\raggedright')
 elif p.startswith('## '):
  q=body
  if p=='## 结论与复核':q.append(r'\clearpage')
  q.append(r'\FloatBarrier\Needspace{9\baselineskip}\section{'+p[3:]+'}')
 elif p.startswith('### '):
  if p[4:] in ['同样加一份胡萝卜，热量能差多少？','单图预测器如何汇聚局部证据','差值损失如何区分单盘误差相同的预测','模型能否估准两餐之间的变化？','哪些餐盘的误差反而增大？','结果复核与实验版本']:q.append(r'\clearpage')
  q.append(r'\Needspace{6\baselineskip}\subsection{'+p[4:]+'}')
 elif p.startswith('**表 '):
  n,cap=p[4:-2].split('　')
 elif p.startswith('|'):
  rows=[[c.strip() for c in l.strip('|').split('|')] for l in p.splitlines()]
  fmt=''.join('r' if c.endswith(':') else 'l' for c in rows.pop(1))
  q.append(r'\begin{table}[!htbp]\centering\caption{'+inline(cap)+r'}\label{t'+n+r'}\small\setlength{\tabcolsep}{4pt}\begin{lrbox}{\ReportTableBox}\begin{tabular}{@{}'+fmt+r'@{}}\toprule')
  for i,row in enumerate(rows):
   if n in ('12','13') and i==6:q.append(r'\midrule')
   q.append(' & '.join(inline(c) for c in row)+r'\\'+(r'\midrule' if i==0 else ''))
  q.append(r'\bottomrule\end{tabular}\end{lrbox}\ifdim\wd\ReportTableBox>\linewidth\resizebox{\linewidth}{!}{\usebox{\ReportTableBox}}\else\usebox{\ReportTableBox}\fi\end{table}')
 elif p.startswith('!['):
  n,cap,f=re.match(r'!\[图 (\d+)　(.*?)\]\(figures/(.*?).png\)',p).groups()
  q.append(r'\begin{figure}'+('[H]' if f in ('carrot','quantitynet','intuition','validation') else '[!htbp]')+r'\centering\includegraphics[width=\linewidth]{'+f+r'.pdf}\caption{'+inline(cap)+r'}\label{f'+n+r'}\end{figure}')
 elif p.startswith('$$'):q.append(r'\begin{equation}'+p[2:-2]+r'\end{equation}')
 elif p.startswith('~~~'):q.append('\\noindent\\begin{minipage}{\\linewidth}\\small\\begin{verbatim}\n'+'\n'.join(p.splitlines()[1:-1])+'\n\\end{verbatim}\n\\end{minipage}')
 elif re.match(r'^\[\d+\]',p):q.append(r'\noindent\hangindent=2em '+inline(p)+r'\par\smallskip')
 else:q.append((r'\Needspace{16\baselineskip}' if p.startswith('下面用同一组') else '')+inline(p)+r'\par')
for name,ls in [('abstract',a),('body',body)]:(output/(name+'.tex')).write_text('\n'.join(ls).replace(r'\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{mix.pdf}',r'\begin{figure}[H]\centering\includegraphics[width=\linewidth]{mix.pdf}'),'utf8')
