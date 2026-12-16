"""Training diagnostics only. No validation or test endpoints."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
w = Path('work')
n = json.loads((w/'split.json').read_text())['sizes'][0]
e = np.memmap(w/'edges.bin', dtype='<u4', mode='r', shape=(n,4))
t,s,d,r = e.T
types = np.fromfile(w/'types.bin', dtype=np.uint8)
first = np.full(len(types), np.iinfo(t.dtype).max, dtype=t.dtype)
np.minimum.at(first,s,t)
np.minimum.at(first,d,t)
print('type, seen in training',np.bincount(types[first <= t[-1]]))
for i in range(14):
 m = r == i
 u,v,h = s[m],d[m],t[m]
 print(i,len(u),'type',np.unique(types[u]),np.unique(types[v]),'new src, dst', (first[u] == h).mean(),(first[v]==h).mean(),'unique',len(pd.unique(u)),len(pd.unique(v)))
