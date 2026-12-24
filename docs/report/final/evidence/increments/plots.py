"""Regenerate the paired-error scatter and two displayed examples with a single, shared scale."""
import numpy as np
from verify import base, col, dif, meta, starts
import math
src=base.parents[1]/'figures'/'src'
target=meta["fields"][1]
ref=np.array([116.70,84.60])
def errors(name):
    return np.abs(dif(col(name,target)))
groups=['quant','rep']
D=[errors(g+'-difference')-errors(g+'-control') for g in groups]
t=lambda x: math.asinh(x/2)*7.14
labels=['green' if a<0 and b<0 else 'hot' if a>0 and b>0 else 'sub' for a,b in zip(*D)]
assert len(D[0])==239 and all(abs(t(k))<33 for a in D for k in a)
counts=[sum(bool(f(x,y)) for x,y in zip(*D)) for f in [lambda x,y:x<0 and y<0,lambda x,y:x<0<y,lambda x,y:x>0>y,lambda x,y:x>0 and y>0]]
assert counts==[79,50,47,63]
s=[]
for tick in [-80,-20,-5,0,5,20,80]:
    s.append(r'\ticks{%.6f}{%d}'%(t(tick),tick))
for i,(x,y) in enumerate(zip(*D)):
    s.append(r'\sample{%.6f}{%.6f}{%s}'%(t(x),-t(y),labels[i]))
for i in [0,1]:
    s.append(r'\example{%.6f}{%.6f}{%s}{%d}'%(t(D[0][i]),-t(D[1][i]),labels[i],i+1))
(src/'scatter.tex').write_text('\n'.join(s)+'\n','utf8',newline='\n')
a=errors('quant-control');b=errors('quant-difference')
s=[]
assert starts[:2].tolist()==[0,3]
for i,tag in enumerate(('first','second')):
    for k,v in [('gt',ref[i]),('zero',ref[i]+dif(col('quant-control',target))[i]),('pair',ref[i]+dif(col('quant-difference',target))[i]),('before',a[i]),('after',b[i]),('diff',D[0][i])]:
        fmt=f'{v:+.2f}' if k=='diff' else f'{v:.2f}'
        s.append(r'\def\%s%s{%s}'%(tag,k,fmt))
(src/'examples.tex').write_text('\n'.join(s)+'\n','utf8',newline='\n')
print('Sample counts:',counts)
