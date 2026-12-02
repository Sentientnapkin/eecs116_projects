import numpy as np, os
from common import *
class CachedFE:
    def __init__(s, name): s.name, s.d = name, {}
    def matches(s, fl, fa, fb):
        if fl.id not in s.d: s.d[fl.id] = np.load(H2 + f'cache/{s.name}/{fl.id}.npz')
        k = f'{fa}_{fb}'
        if k not in s.d[fl.id].files: return None
        m = s.d[fl.id][k]
        return (m[:, 0:2].astype(float), m[:, 2:4].astype(float), m[:, 4].astype(float)) if len(m) else None
