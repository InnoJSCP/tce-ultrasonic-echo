import numpy as np, pandas as pd, io
def load(path):
    with open(path,'r',errors='ignore') as f: lines=f.read().splitlines()
    i=[k for k,l in enumerate(lines) if l.strip().startswith('-9') or (l.strip() and l.strip()[0] in '-0123456789' and ',' in l and 'E' in l)][0]
    a=np.array([[float(x) for x in l.strip().rstrip(',').split(',')] for l in lines[i:] if l.strip()])
    return a[:,0],a[:,1],a[:,2]   # t, CH1 (received), CH2 (transmitted)
