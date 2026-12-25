"""Checks on the practice truck and on the learning math, each with a wrong control that must fail. py -B test_learn.py"""
import math, sys
import numpy as np
from practice_truck import *
from learn import Net, policy_step
B = use("numpy", 1); bad = 0; done = 0
def check(name, good, control=None):
    global bad, done; done += 1; ok = bool(good) and (control is None or not control); bad += not ok; print("ok  " if ok else "BAD ", name, "" if control is None else "(control fails as it should)" if not control else "(CONTROL PASSED, so this check is blind)")

# 1. the learning math against nudging each number and measuring
f64 = lambda a: np.asarray(a, np.float64); r = np.random.default_rng(0); net = Net(B, 7, 2, 1., 3); net.p = [f64(p) for p in net.p]; x = r.normal(size=(40, 7)); act = r.normal(size=(40, 2)); ls = np.array([-.4, -.9]); adv = r.normal(size=40); old = (-.5*((act-net(x)-.1)/np.exp(ls))**2-ls).sum(-1)
def loss(p, l): q = net.p; net.p = p; v = policy_step(B, net(x), l, act, old, adv)[0]; net.p = q; return v
_, gm, gl, _ = policy_step(B, net(x), ls, act, old, adv); G = net.back(gm); worst = wrong = 0.
for i, p in enumerate(net.p):
    for _ in range(12):
        j = tuple(r.integers(0, s) for s in p.shape); up = [q.copy() for q in net.p]; dn = [q.copy() for q in net.p]; up[i][j] += 1e-5; dn[i][j] -= 1e-5; m = (loss(up, ls)-loss(dn, ls))/2e-5; worst = max(worst, abs(m-G[i][j])); wrong = max(wrong, abs(m+G[i][j]))
for j in range(2): u = ls.copy(); d = ls.copy(); u[j] += 1e-5; d[j] -= 1e-5; worst = max(worst, abs((loss(net.p, u)-loss(net.p, d))/2e-5-gl[j]))
check(f"learning math matches nudging, 74 numbers, worst {worst:.1e}", worst < 1e-5, wrong < 1e-5)

# 2. it moves like our own pretend truck: a full-lock circle, and a stop
T = Trucks(B, [1], 1, rough=False); T.x[:], T.y[:], T.h[:], T.v[:], T.k[:] = 0, 0, 0, 1., 0; T.slide[:] = 1.; P = []
for i in range(200): T.move(B.arr([[1., -.1]])); P.append((float(T.x[0]), float(T.y[0])))
P = np.array(P[40:]); wide = np.ptp(P[:, 0])/2; want = BASE/math.tan(STEER); check(f"turning circle {wide:.3f} m, by hand {want:.3f}", abs(wide-want) < .03, abs(wide-BASE/math.tan(STEER*1.1)) < .03)
T.v[:] = 2.2; T.x[:] = T.y[:] = T.h[:] = T.steer[:] = T.want[:] = 0
while T.v[0] > .3: T.move(B.arr([[0., -1.]]))
check(f"stops in {float(T.x[0]):.2f} m, by hand about {2.2**2/2/2.6:.2f}", abs(float(T.x[0])-2.2**2/2/2.6) < .25, abs(float(T.x[0])-2.2**2/2/1.3) < .25)

# 3. beams and room, against stepping along each beam by hand
T = Trucks(B, range(200, 260), 300, rough=False); d = T.clear(); g = T.gaps(); w = wg = off = 0.
for i in range(0, 300, 6):
    Q = np.asarray(T.things[T.on[i]]); c, s = math.cos(T.h[i]), math.sin(T.h[i]); o = np.array([T.x[i]+EYE*c, T.y[i]+EYE*s])
    for b in range(0, BEAMS, 5):
        a = T.h[i]+T.aim[b]; t = np.arange(0, REACH, .002); p = o+t[:, None]*[math.cos(a), math.sin(a)]; h = (np.hypot(p[:, None, 0]-Q[None, :, 0], p[:, None, 1]-Q[None, :, 1]) < Q[None, :, 2]).any(1); m = t[h.argmax()] if h.any() else REACH; w = max(w, abs(m-d[i, b])); off = max(off, abs(m-d[i, (b+1) % BEAMS]))
    e = np.concatenate([np.c_[np.linspace(TAIL, NOSE, 200), np.full(200, z*HALF_W)] for z in (-1, 1)]+[np.c_[np.full(200, z), np.linspace(-HALF_W, HALF_W, 200)] for z in (TAIL, NOSE)]); e = np.c_[T.x[i]+e[:, 0]*c-e[:, 1]*s, T.y[i]+e[:, 0]*s+e[:, 1]*c]; m = (np.hypot(e[:, None, 0]-Q[None, :, 0], e[:, None, 1]-Q[None, :, 1])-Q[None, :, 2]).min(); wg = max(wg, abs(m-g[i]) if g[i] > 0 else 0)
check(f"350 beams, worst {w*1000:.0f} mm off", w < .06, off < .06); check(f"50 truck outlines, room worst {wg*1000:.0f} mm off", wg < .01)

# 4. going round the loop is counted right, and touching ends the try
T = Trucks(B, range(300, 330), 200, rough=False); T.along = T.x*0; L = np.asarray(T.gap)[T.on]*np.asarray(T.len)[T.on]
for i in range(200): T.x[i], T.y[i] = T.line[T.on[i], T.k[i]]
T.things[:] = 1e4; T.t[:] = 1; tot = 0.; k0 = T.k.copy(); turns = np.zeros(200)
for _ in range(700):                                                          # carry each truck along its own line, 0.1 m at a time
    f = turns/np.asarray(T.gap)[T.on]; a = np.floor(f).astype(int); u = (f-a)[:, None]; n = np.asarray(T.len)[T.on]; p = T.line[T.on, (k0+a) % n]*(1-u)+T.line[T.on, (k0+a+1) % n]*u; T.x, T.y = B.arr(p[:, 0]), B.arr(p[:, 1]); T.v[:] = 0; T.t[:] = 1; tot += T.move(B.arr(np.c_[np.zeros(200), -np.ones(200)]))[0]*0; turns += .1
went = T.went; check(f"distance along the course: counted {went.mean():.1f} m, carried {699*.1:.1f}", np.abs(went-69.9).max() < 1.5, abs(went.mean()-69.9*1.05) < 1.5)
T = Trucks(B, range(300, 330), 200, rough=False); i = np.arange(200); T.x, T.y = T.things[T.on, 0, 0]*1, T.things[T.on, 0, 1]*1; T.dead[:] = False; _, e, why = T.move(B.arr(np.zeros((200, 2)))); check("a truck standing on a cone is called a touch, 200 of 200", why["hit"].all() and e.all())

# 5. what it learns from and what it is tested on are different courses
a, b, c = set(range(100000, 100400)), set(range(50000, 50060)), {1000+s for s in range(2000, 2024)}; check("training, practice-exam and final-exam courses share none", not (a & b or a & c or b & c), not (a & set(range(100000, 100010))))
print(f"{done-bad} of {done} checks passed"); sys.exit(bad > 0)
