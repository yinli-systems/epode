import statistics, collections
from pilot_inspect import rows
from tex_metrics import *
R = list(rows("raw/math/pilot/math-ai__AutoMathText/data/arxiv/0.70-0.80/0.77-0.78.jsonl"))
tr = sorted(tex_ratio(r["text"]) for r in R); print("tex_ratio q", [round(tr[int(len(tr)*q)],3) for q in (.05,.25,.5,.75,.9,.95,.99)])
d = [debris_lines(r["text"]) for r in R]; print("debris>=6", sum(x>=6 for x in d)/len(d), "debris>=3", sum(x>=3 for x in d)/len(d))
b = [bib_frac(r["text"]) for r in R]; print("bib>0.3", sum(x>.3 for x in b)/len(b))
L = [len(r["text"]) for r in R]; print("<8000", sum(x<8000 for x in L)/len(L), ">400k", sum(x>400000 for x in L)/len(L))
hi = [r for r in R if tex_ratio(r["text"])>0.2][:3]
for r in hi: print("-----HI", round(tex_ratio(r["text"]),3), len(r["text"])); print(r["text"][2000:2600])
for r in [r for r in R if debris_lines(r["text"])>=6][:2]: print("-----DEBRIS"); print(r["text"][:500])
