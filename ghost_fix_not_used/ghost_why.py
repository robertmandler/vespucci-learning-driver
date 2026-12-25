"""Which condition keeps a ghost in the map? py -B ghost_why.py <course>"""
import sys, math; import numpy as np; from score import *
from collections import Counter
def look(seed):
    W = Crossing(seed); last = {}; old = hand.Driver.gone; C = Counter()
    def gone(self, now):
        m = self.map; C["calls"] += 1; before = self.let_go; r = old(self, now); C["let go"] += self.let_go-before; C["held: more than one person"] += now-self.crowd < 5.; return r
    hand.Driver.gone = gone
    def watch(T, D): W(T, D); last.update(T=T, D=D)
    run.Driver = hand.Driver
    try: T, D, L, R = run.course(seed, mount="layout 5", laps=1, rocks=[0, 4, 6, 8][seed % 4], hills=[.1, .25, .4][seed % 3], top=2.2, watch=watch, patience=40.)
    finally: hand.Driver.gone = old
    m = D.map; v, u = np.nonzero(D.bad & (m.firm == 0) & (D.now-m.t > 10) & (D.away < 3)); print("course", seed, "|", D.why, "| laps", R["laps"], "|", dict(C), "| old soft spots", len(v), " never seen empty before:", int(np.isnan(m.base[v, u]).sum()), " height over the ground before:", np.round(np.nanpercentile((m.hi-m.base)[v, u], [0, 50, 100]), 2) if np.isfinite(m.base[v, u]).any() else "-")
for s in map(int, sys.argv[1:]): look(s)
