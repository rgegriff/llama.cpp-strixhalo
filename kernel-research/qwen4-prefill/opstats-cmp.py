#!/usr/bin/env python3
# cmp.py a.err [b.err]: op profile sorted by time, optionally against a second profile
import re,sys
def load(f):
    d={}; tot=None
    for l in open(f, errors='replace'):
        m=re.search(r'synchronized time per evaluation: ([\d.]+) ms',l)
        if m: tot=float(m.group(1))
        m=re.search(r'op_stats:\s+(op|fused)\s+(.*?)\s+([\d.]+)\s+([\d.]+) ms\s+([\d.]+) us each',l)
        if m: d[m.group(2).strip()]=(float(m.group(3)),float(m.group(4)),float(m.group(5)))
    return tot,d
ta,a=load(sys.argv[1])
b=None
if len(sys.argv)>2: tb,b=load(sys.argv[2])
print('total ms', ta, (tb if b else ''))
keys=set(a)|(set(b) if b else set())
rows=sorted(keys,key=lambda k:-(a.get(k,(0,0,0))[1]))
n=int(sys.argv[3]) if len(sys.argv)>3 else 40
for k in rows[:n]:
    v=a.get(k,(0,0,0)); s=f"{k[:60]:60s} {v[0]:5.0f} {v[1]:7.2f}ms {100*v[1]/ta:4.1f}% {v[2]:7.0f}us"
    if b is not None:
        w=b.get(k,(0,0,0)); s+=f" | {w[0]:5.0f} {w[1]:7.2f}ms {w[2]:7.0f}us  d={w[1]-v[1]:+7.2f}ms"
    print(s)
if b is not None:
    for k in sorted(set(b)-set(rows[:n]), key=lambda k:-b[k][1])[:12]:
        w=b[k]; v=a.get(k,(0,0,0)); print(f"{k[:60]:60s} {v[0]:5.0f} {v[1]:7.2f}ms            | {w[0]:5.0f} {w[1]:7.2f}ms {w[2]:7.0f}us  d={w[1]-v[1]:+7.2f}ms")
