"""Regenerate the TikZ scatter points from the 30 paired training records."""
import csv
from collections import Counter
from pathlib import Path

here=Path(__file__).resolve().parent
pairs=list(csv.reader((here.parents[1]/"evidence"/"carrot.csv").read_text("utf-8-sig").splitlines()))[1:]
coords=Counter((x,y) for _,x,y in pairs)
assert len(pairs)==30 and len(coords)==27 and max(coords.values())==2
examples={('14.0','5.8'),('118.3','59.0'),('147.9','73.7')}
assert all(coords[pt]==1 for pt in examples)
points=[]
for (x,y),n in coords.items():
    if (x,y) in examples:continue
    points.append(r'\node[fill=green,circle,minimum size=1.45mm] at ('+x+','+y+') {};')
    if n==2:
        points.append(r'\node[draw=green,circle,line width=.5pt,minimum size=2.85mm] at ('+x+','+y+') {};')
(here/"points.tex").write_text('\n'.join(points)+'\n','utf8',newline='\n')
