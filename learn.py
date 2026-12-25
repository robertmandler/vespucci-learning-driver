"""Teaches a small network to drive the practice truck, by trying and being scored (the textbook method called PPO).
Written from scratch, with the learning math worked out by hand, so it needs no training library. test_learn.py checks that math.
py -B learn.py numpy 1024 200 out.npz [seed]      or on a big graphics card:      python learn.py torch 8192 1500 out.npz"""
import sys, time, math
import numpy as np
from practice_truck import use, Trucks, SEES, DOES, CROWD
WIDE = 96; FAR = 30.        # m in 45 s. A try only counts as driven if it touched nothing AND got this far. Without that, standing still looks perfect

class Net:
    """Two hidden layers of 96. Remembers what it needs to work out which way to change each number."""
    def __init__(self, B, ins, outs, last=.01, seed=0):
        r = np.random.default_rng(seed); q = lambda a, b, g: B.arr(np.linalg.qr(r.normal(size=(max(a, b), min(a, b))))[0][:a, :b]*g if a >= b else np.linalg.qr(r.normal(size=(b, a)))[0].T*g)
        self.B = B; self.p = [q(ins, WIDE, 1.4), B.zeros(WIDE), q(WIDE, WIDE, 1.4), B.zeros(WIDE), q(WIDE, outs, last), B.zeros(outs)]
    def __call__(self, x):
        t, p = self.B.xp.tanh, self.p; self.x = x; self.a = t(x@p[0]+p[1]); self.b = t(self.a@p[2]+p[3]); return self.b@p[4]+p[5]
    def back(self, g):
        """g: how the score changes with each output. Returns the same for every number in the net."""
        p, a, b = self.p, self.a, self.b; g2 = (g@p[4].T)*(1-b*b); g1 = (g2@p[2].T)*(1-a*a); return [self.x.T@g1, g1.sum(0), a.T@g2, g2.sum(0), b.T@g, g.sum(0)]

class Adam:
    def __init__(self, n): self.m = [0.]*n; self.s = [0.]*n; self.t = 0
    def __call__(self, P, G, rate, most=.5):
        size = math.sqrt(sum(float((g*g).sum()) for g in G)); k = min(1., most/(size+1e-6)); self.t += 1; out = []
        for i, (p, g) in enumerate(zip(P, G)):
            g = g*k; self.m[i] = .9*self.m[i]+.1*g; self.s[i] = .999*self.s[i]+.001*g*g; out.append(p-rate*(self.m[i]/(1-.9**self.t))/((self.s[i]/(1-.999**self.t))**.5+1e-5))
        return out

def policy_step(B, mu, ls, act, old, adv, clip=.2, calm=.003, pull=.3):
    """How the score changes with the net's outputs and with how much it wanders. Returns (loss, d/d mu, d/d ls, ratio).
    pull: asking for more than full lock costs a little. Without it the net drifted to 1.5 on a scale that ends at 1, where no small wander changes anything, so it could never learn its way out."""
    xp = B.xp; sd = xp.exp(ls); z = (act-mu)/sd; lp = (-.5*z*z-ls).sum(-1); ratio = xp.exp(xp.clip(lp-old, -10, 10)); n = len(act); held = xp.clip(ratio, 1-clip, 1+clip)
    use_free = (ratio*adv <= held*adv); loss = -float(xp.minimum(ratio*adv, held*adv).mean())-calm*float(ls.sum())+pull*float(((mu-xp.clip(mu, -1, 1))**2).sum())/n; w = -(ratio*adv*use_free)/n
    return loss, w[:, None]*z/sd+2*pull*(mu-xp.clip(mu, -1, 1))/n, (w[:, None]*(z*z-1)).sum(0)-calm, ratio

def save(path, B, pi, ls, note, vf=None): np.savez(path, **{f"p{i}": B.out(p).astype(np.float32) for i, p in enumerate(pi.p)}, **({f"v{i}": B.out(p).astype(np.float32) for i, p in enumerate(vf.p)} if vf else {}), ls=B.out(ls), note=np.array(note))
def load(path): z = np.load(path); return [z[f"p{i}"] for i in range(6)]

def exam(B, pi, seeds, n=256, seconds=45, still=False):
    """Fresh trucks on courses it has not trained on, no wandering. One try each. still=True: the wrong control, a driver that knows nothing."""
    T = Trucks(B, seeds, n); xp = B.xp; live = ~T.dead; count = int(live.sum()); hit = live & ~live; out = met = hit; went = B.zeros(n); held = 0.
    for _ in range(int(seconds*12)):
        a = pi(T.look()) if not still else xp.concatenate([B.uniform(-1, 1, n, 1), B.zeros(n, 1)], -1); _, e, w = T.move(a); hit = hit | (live & w["hit"]); out = out | (live & w["out"]); met = met | (live & w["person"]); went = xp.where(live, T.went, went); live = live & ~e; held += float((live & (T.v < .15)).sum())/12
        if not bool(live.any()): break
    ok = ~T.dead; return dict(tries=count, clean=count-int(hit.sum())-int(out.sum()), drove=int((ok & ~hit & ~out & (went >= FAR)).sum()), touched=int(hit.sum())-int(met.sum()), person=int(met.sum()), left=int(out.sum()), still_s=round(held/count, 1), metres=round(float(went.sum())/count, 1))

def train(B, n, rounds, path, seed=0, many=400, steps=32, passes=4, batch=None, say=20, seconds=1e9, test=range(50000, 50060), begin=None, ramp=250, cost=(10., 30., 400), calm=.003, clock=False):
    """begin: carry on from a saved driver. If its judge was not saved, only the judge learns for the first 12 rounds, so a fresh one can not spoil the driver.
    clock: the lesson plan goes by the share of the time used, not by rounds. Everybody is out walking by 15 %, touching has its full price by 45 %, and the push to wander is gone by 60 %."""
    xp = B.xp; T = Trucks(B, range(100000+1000*seed, 100000+1000*seed+many), n); pi, vf = Net(B, SEES, DOES, .01, seed), Net(B, SEES, 1, 1., seed+1); pi.p[5] = B.arr([0., .2]); ls = B.arr(np.full(DOES, -.7)); A, V = Adam(7), Adam(6); rate = 3e-4; batch = batch or max(2048, n*steps//8); t0 = time.time(); log = []; best = -1.
    hold = 0
    if begin:
        z = np.load(begin); pi.p = [B.arr(z[f"p{i}"].astype(float)) for i in range(6)]; ls = B.arr(z["ls"].astype(float)); hold = 0 if "v0" in z else 12; ls = xp.clip(ls, -1.2, None)      # enough wander to find something new
        if "v0" in z: vf.p = [B.arr(z[f"v{i}"].astype(float)) for i in range(6)]
    o = T.look()
    for it in range(rounds):
        T.crowd = CROWD*min(1., it/ramp) if ramp else CROWD; late_ = max(0, it-ramp)/cost[2]; push = calm; floor = -2.5
        if clock: f = (time.time()-t0)/seconds; T.crowd = CROWD*min(1., f/.15); late_ = max(0., f-.15)/.3; push = calm*max(0., 1-f/.6); floor = -1.7 if f < .75 else -2.5      # keeps nudging by at least .18 until three quarters through, so it can still find its way out of a bad habit
        T.cost = cost[0]+(cost[1]-cost[0])*min(1., late_)      # touching gets dearer once it can drive. Dear from the start, it learns to stand still
        #                         # few people at first, then the full crowd. The exam always has the full crowd
        O, X, P, R, E, Y = [], [], [], [], [], []
        for _ in range(steps):
            mu = pi(o); a = mu+xp.exp(ls)*B.normal(n, DOES); z = (a-mu)/xp.exp(ls); O.append(o); X.append(a); P.append((-.5*z*z-ls).sum(-1)); Y.append(vf(o)[:, 0]); r, e, w = T.move(a); void = T.dead; late = w["late"]
            r = xp.where(void, 0*r, r); o2 = T.look(); r = r+xp.where(late, .99*vf(o2)[:, 0], 0*r)     # out of time is not a failure: it would have gone on
            T.start(e); o = xp.where(e[:, None], T.look(), o2) if bool(e.any()) else o2; R.append(r); E.append(e)
        nxt, g, G = vf(o)[:, 0], B.zeros(n), [None]*steps
        for i in reversed(range(steps)): go = 1.-E[i]*1.; g = R[i]+.99*nxt*go-Y[i]+.99*.95*go*g; G[i] = g; nxt = Y[i]
        O, X, P, G, Y = [xp.concatenate(q) for q in (O, X, P, G, Y)]; ret = G+Y; G = (G-G.mean())/(G.std()+1e-6); kl = 0.
        for _ in range(passes):
            q = B.shuffle(len(O))
            for i in range(0, len(q)-batch+1, batch):
                j = q[i:i+batch]; mu = pi(O[j]); _, gm, gl, ratio = policy_step(B, mu, ls, X[j], P[j], G[j], calm=push)
                if it >= hold: new = A(pi.p+[ls], pi.back(gm)+[gl], rate); pi.p, ls = new[:6], xp.clip(new[6], floor, 0.)
                d = vf(O[j])[:, 0]-ret[j]; vf.p = V(vf.p, vf.back((d/len(j))[:, None]), 1e-3); kl = float((ratio-1-xp.log(ratio)).mean())
            if kl > .02: break
        rate = max(5e-5, rate/1.5) if kl > .02 else min(1e-3, rate*1.1) if kl < .006 else rate
        if it % say == say-1 or it == rounds-1 or time.time()-t0 > seconds:
            x = exam(B, pi, test); score = x["drove"]/x["tries"]+x["metres"]/100; log.append((it+1, x)); print(f'{it+1:5d}  {time.time()-t0:6.0f}s  drove {x["drove"]}/{x["tries"]}  clean {x["clean"]}  touched {x["touched"]}  person {x["person"]}  left {x["left"]}  {x["metres"]} m each, {x["still_s"]} s still   wander {float(xp.exp(ls).mean()):.2f}', flush=True)
            if score > best: best = score; save(path, B, pi, ls, f"round {it+1}, {n} trucks, seed {seed}: {x}", vf)
            save(str(path).replace(".npz", "_latest.npz"), B, pi, ls, f"round {it+1}, not the best, the latest: {x}", vf)
        if time.time()-t0 > seconds: break
    return pi, log

if __name__ == "__main__":
    s = int(sys.argv[5]) if len(sys.argv) > 5 else 0; B = use(sys.argv[1], s); print(B.name, getattr(B, "d", ""), "knows nothing:", exam(B, None, range(50000, 50060), still=True), flush=True); train(B, int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], s)
