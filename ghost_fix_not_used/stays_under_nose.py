"""Two people walk up to the stopped truck together. One walks off. The other stays, right under the nose where the truck can not see. Does it drive into them?
py -B stays_under_nose.py [tries]. Four drivers: before the ghost fix, with it, with it but its one-person rule taken out, and a deliberately wrong one that forgets everything near the nose."""
import sys, math; from concurrent.futures import ProcessPoolExecutor; import numpy as np; import run, driver as new, driver_before_ghost_fix as old
from run import *
LINE = np.c_[np.arange(5, 38, .25), np.full(132, 22.)]
class NoCrowd(new.Driver):
    def gone(self, now): self.crowd = -99.; k = new.nd.label; new.nd.label = lambda *a, **q: (None, 1); super().gone(now); new.nd.label = k
class Forgets(new.Driver):
    def gone(self, now): m = self.map; k = (self.away < 1.5) & (now-m.t > .6) & np.isfinite(m.base); m.lo[k] = m.hi[k] = m.base[k]; m.up[k] = 0; m.walk[k] = -99.
WHO = dict(before=old.Driver, fixed=new.Driver, no_one_person_rule=NoCrowd, forgets=Forgets)
def one(a):
    seed, who, feel, alone = a; r = np.random.default_rng(seed); w = World(seed, hills=.05); T = Truck(w, 5, 22, 0, mount="layout 5", seed=seed, grip=2.7); D = WHO[who](LINE, (), top=2.2, closed=False, ground="dry dirt"); at = r.uniform(10, 18); s = r.choice([-1, 1]); S = {}
    ahead, side, hA, v = r.uniform(.28, .75), r.uniform(-.25, .25), r.choice([.6, 1.1, 1.7]), r.uniform(.6, 1.4); gapB = r.uniform(.45, .8); out = r.uniform(0, 1.)
    def go(p, x, y, v): d = math.hypot(x-p["x"], y-p["y"]); p["vx"], p["vy"] = ((x-p["x"])/d*v, (y-p["y"])/d*v) if d > .06 else (0., 0.); return d <= .06
    def watch(T, D):
        if T.x < at: return
        if not S: S.update(A=dict(x=T.x+NOSE+2.6, y=22+s*1.6, vx=0., vy=0., r=.2, h=hA), B=dict(x=T.x+NOSE+2.6+gapB, y=22+s*1.6, vx=0., vy=0., r=.2, h=1.7), t=T.t, stop=None); w.people += [S["B"]] if alone else [S["A"], S["B"]]
        if S["stop"] is None:
            if abs(T.v) < .02 and T.t-S["t"] > .5: S["stop"] = T.t; S["x"] = T.x+NOSE
            elif T.t-S["t"] < 1.2: [go(p, p["x"], 22., v) for p in (S["A"], S["B"])]; return
            else: [p.update(vx=0., vy=0.) for p in (S["A"], S["B"])]; return
        x = S["x"]; S["in"] = S.get("in") or go(S["A"], x+ahead, 22+side, v)
        if S["in"]: S["A"]["vx"] = S["A"]["vy"] = 0.
        if not S.get("near"): S["near"] = go(S["B"], x+ahead+gapB, 22+side, v); S["tn"] = T.t
        elif T.t-S["tn"] > out: S["B"]["vx"], S["B"]["vy"] = 0., -s*v
    R = drive(T, D, 45, watch=watch, laps=1, patience=25., feel=feel, quit=lambda T, sat: T.x > 34); return who, feel, alone, seed, sum(h[1] == "person" for h in T.hits) > 0, bool(S.get("near")), T.x > S.get("x", 99)+1, round(max([h[2] for h in T.hits if h[1] == "person"], default=0), 2)
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40; J = [(s, q, f, False) for f in (True, False) for q in WHO for s in range(n)]+[(s, q, True, True) for q in ("before", "fixed") for s in range(n)]
    with ProcessPoolExecutor(5) as p: R = list(p.map(one, J, chunksize=4))
    for f, al in ((True, False), (False, False), (True, True)):
        for q in WHO:
            K = [x for x in R if x[:3] == (q, f, al)]
            if K: print("only one person, who leaves " if al else "one stays under the nose    ", "feelers on " if f else "feelers off", f"{q:20s} staged {sum(x[5] for x in K):3d} of {len(K)} | drove into them {sum(x[4] for x in K):3d} (fastest {max(x[7] for x in K)} m/s) | went on {sum(x[6] for x in K):3d}  tries hit: {[x[3] for x in K if x[4]][:12]}")
