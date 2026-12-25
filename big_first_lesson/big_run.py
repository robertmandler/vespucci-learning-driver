"""For a computer with a big graphics card. python big_run.py <minutes for the training> [cpu]
1. Gives the same trucks to the ordinary math and to the graphics card, and stops if the answers differ. 2. Trains several drivers one after another in the time given. 3. Saves each in this folder."""
import sys, time; import numpy as np; from practice_truck import use, Trucks, Torch, DOES, WALKERS; from learn import Net, policy_step, train, exam
def same(dev=None, spoil=0.):
    A, B = use("numpy", 1), Torch(1, dev); n = 200; S = range(100000, 100008); a, b = Trucks(A, S, n, rough=False), Trucks(B, S, n, rough=False); worst = {}
    for k, v in list(a.__dict__.items()):
        if isinstance(v, np.ndarray): setattr(b, k, B.xp.as_tensor(v.copy(), device=B.d) if v.dtype == bool else B.ints(v) if v.dtype.kind == "i" else B.arr(v))
    r = np.random.default_rng(0); far = 0*a.pt+1e9; a.pt = far; b.pt = B.arr(far)              # nobody new walks in: that is a dice roll, and the dice differ
    for i in range(12):
        x, y = a.look(), B.out(b.look()); act = r.uniform(-1, 1, (n, DOES)); p, e, _ = a.move(A.arr(act)); q, f, _ = b.move(B.arr(act+spoil)); f = B.out(f)
        for name, u, v in (("what it sees", x, y), ("score", p, B.out(q)), ("place", np.c_[a.x, a.y, a.h], np.c_[B.out(b.x), B.out(b.y), B.out(b.h)])): worst[name] = max(worst.get(name, 0), float(np.quantile(np.abs(u-v), .999)))
        worst["ended differently"] = max(worst.get("ended differently", 0), float((e != f).mean()))
        a.px = a.px*0+9e3; b.px = b.px*0+9e3
    P, Q = Net(A, 88, 2, 1., 3), Net(B, 88, 2, 1., 3); o, g = r.normal(size=(64, 88)), r.normal(size=(64, 2)); P(A.arr(o)); Q(B.arr(o)); worst["learning math"] = max(float(np.abs(u-B.out(v)).max()/(np.abs(u).max()+1e-9)) for u, v in zip(P.back(A.arr(g)), Q.back(B.arr(g)))); return worst
def good(w): return w["what it sees"] < .01 and w["score"] < .02 and w["place"] < .01 and w["ended differently"] <= .01 and w["learning math"] < 1e-3
if __name__ == "__main__":
    dev = "cpu" if "cpu" in sys.argv else None; w = same(dev); bad = same(dev, .3); print({k: round(v, 5) for k, v in w.items()}, "AGREES" if good(w) else "DIFFERS", "| wrong on purpose:", "caught" if not good(bad) else "NOT CAUGHT", flush=True)
    if not good(w) or good(bad): sys.exit("stopped: do not train on this")
    end = time.time()+60*float(sys.argv[1]); B = Torch(0, dev); T = Trucks(B, range(100000, 100020), 8192 if B.d != "cpu" else 256); t = time.time(); [T.move(B.normal(T.n, DOES)) and T.look() for _ in range(5)]; float(T.x.sum()); print(B.d, "ms for one decision of", T.n, "trucks:", round((time.time()-t)*200), flush=True); del T
    J = [(8192, 1), (16384, 2)]
    for i, (n, seed) in enumerate(J):
        left = (end-time.time())/(len(J)-i)
        if left > 20: print("== trucks", n, "seed", seed, "minutes", round(left/60, 1), flush=True); train(Torch(seed, dev), n if B.d != "cpu" else 256, 10**6, f"big_{n}_{seed}.npz", seed, many=1500 if B.d != "cpu" else 20, say=50 if B.d != "cpu" else 5, seconds=left, clock=True)
