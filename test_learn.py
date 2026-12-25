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
T = Trucks(B, [1], 1, rough=False); T.hilly[:] = 0; T.rules = False; T.pt[:] = 1e9; T.px[:] = 9e3; T.x[:], T.y[:], T.h[:], T.v[:], T.k[:] = 0, 0, 0, 1., 0; T.slide[:] = 1.; P = []
for i in range(200): T.move(B.arr([[1., -.1]])); P.append((float(T.x[0]), float(T.y[0])))
P = np.array(P[40:]); wide = np.ptp(P[:, 0])/2; want = BASE/math.tan(STEER); check(f"turning circle {wide:.3f} m, by hand {want:.3f}", abs(wide-want) < .03, abs(wide-BASE/math.tan(STEER*1.1)) < .03)
T.v[:] = 2.2; T.x[:] = T.y[:] = T.h[:] = T.steer[:] = T.want[:] = 0
while T.v[0] > .3: T.move(B.arr([[0., -1.]]))
check(f"stops in {float(T.x[0]):.2f} m, by hand about {2.2**2/2/2.6:.2f}", abs(float(T.x[0])-2.2**2/2/2.6) < .25, abs(float(T.x[0])-2.2**2/2/1.3) < .25)

# 3. beams and room, against stepping along each beam by hand
T = Trucks(B, range(200, 260), 300, rough=False); T.pt[:] = 1e9; d = T.clear(); g = T.gaps(); print('    people in view of', int((T.px < 1e3).any(1).sum()), 'of 300 trucks'); w = wg = off = 0.
for i in np.flatnonzero(~T.dead)[:50]:                                          # not the ones set down on a rock
    Q = np.asarray(T.around()[i]); c, s = math.cos(T.h[i]), math.sin(T.h[i]); o = np.array([T.x[i]+EYE*c, T.y[i]+EYE*s])
    for b in range(0, BEAMS, 5):
        a = T.h[i]+T.aim[b]; t = np.arange(0, REACH, .002); p = o+t[:, None]*[math.cos(a), math.sin(a)]; h = (np.hypot(p[:, None, 0]-Q[None, :, 0], p[:, None, 1]-Q[None, :, 1]) < Q[None, :, 2]).any(1); m = t[h.argmax()] if h.any() else REACH; w = max(w, abs(m-d[i, b])); off = max(off, abs(m-d[i, (b+1) % BEAMS]))
    e = np.concatenate([np.c_[np.linspace(TAIL, NOSE, 200), np.full(200, z*HALF_W)] for z in (-1, 1)]+[np.c_[np.full(200, z), np.linspace(-HALF_W, HALF_W, 200)] for z in (TAIL, NOSE)]); e = np.c_[T.x[i]+e[:, 0]*c-e[:, 1]*s, T.y[i]+e[:, 0]*s+e[:, 1]*c]; m = (np.hypot(e[:, None, 0]-Q[None, :, 0], e[:, None, 1]-Q[None, :, 1])-Q[None, :, 2]).min(); wg = max(wg, abs(m-min(g[i], T.person[i])) if min(g[i], T.person[i]) > 0 else 0)
check(f"350 beams, worst {w*1000:.0f} mm off", w < .06, off < .06); check(f"50 truck outlines, room worst {wg*1000:.0f} mm off", wg < .01)

# 4. going round the loop is counted right, and touching ends the try
T = Trucks(B, range(300, 330), 200, rough=False); T.px[:] = 9e3; T.pt[:] = 1e9; T.along = T.x*0; L = np.asarray(T.gap)[T.on]*np.asarray(T.len)[T.on]
for i in range(200): T.x[i], T.y[i] = T.line[T.on[i], T.k[i]]
T.things[:] = 1e4; T.t[:] = 1; tot = 0.; k0 = T.k.copy(); turns = np.zeros(200)
for _ in range(700):                                                          # carry each truck along its own line, 0.1 m at a time
    f = turns/np.asarray(T.gap)[T.on]; a = np.floor(f).astype(int); u = (f-a)[:, None]; n = np.asarray(T.len)[T.on]; p = T.line[T.on, (k0+a) % n]*(1-u)+T.line[T.on, (k0+a+1) % n]*u; T.x, T.y = B.arr(p[:, 0]), B.arr(p[:, 1]); T.v[:] = 0; T.t[:] = 1; tot += T.move(B.arr(np.c_[np.zeros(200), -np.ones(200)]))[0]*0; turns += .1
went = T.went; check(f"distance along the course: counted {went.mean():.1f} m, carried {699*.1:.1f}", np.abs(went-69.9).max() < 1.5, abs(went.mean()-69.9*1.05) < 1.5)
T = Trucks(B, range(300, 330), 200, rough=False); i = np.arange(200); T.x, T.y = T.things[T.on, 0, 0]*1, T.things[T.on, 0, 1]*1; T.dead[:] = False; _, e, why = T.move(B.arr(np.zeros((200, 2)))); check("a truck standing on a cone is called a touch, 200 of 200", why["hit"].all() and e.all())

# hills: the tilt against walking a height map by hand, and a stop on a slope
T = Trucks(B, range(400, 430), 300, rough=False); wv = np.asarray(T.wave)[T.on]; k = np.hypot(wv[:, :, 0], wv[:, :, 1]); H = lambda x, y: ((np.sin(x[:, None]*wv[:, :, 0]+y[:, None]*wv[:, :, 1]+wv[:, :, 2])/k).sum(1))*np.asarray(T.hilly)[T.on]*.55
c, s = np.cos(T.h), np.sin(T.h); e = .01; m = np.arctan((H(T.x+e*c, T.y+e*s)-H(T.x-e*c, T.y-e*s))/(2*e)); t_ = np.asarray(T.tilt()); check(f"tilt of 300 trucks, worst {np.degrees(np.abs(m-t_).max()):.2f} degrees off, steepest {np.degrees(np.abs(t_).max()):.0f}", np.abs(m-t_).max() < .01, np.abs(m+t_).max() < .01)
T = Trucks(B, range(300, 330), 200, rough=False); T.px[:, 0] = T.x+.3; T.py[:, 0] = T.y; T.pu[:] = T.pv[:] = 0; T.pt[:] = 1e9; T.dead[:] = False; T.v[:100] = 1.; T.v[100:] = 0; _, e, why = T.move(B.arr(np.c_[np.zeros(200), np.r_[np.zeros(100), -np.ones(100)]])); check("rolling into a person is called that, 100 of 100. A person walking into the standing truck is not", why["person"][:100].all() and not why["person"][100:].any())

# 4b. looking twice must not make time pass. The trainer looks twice whenever a truck is put down somewhere new. Until 24 December that wiped out the picture it judges moving people by
import practice_truck as pt_
T = Trucks(B, range(300, 310), 50, rough=False); S = []; good_, off_ = [], []
for i_ in range(9):
    T.look(); o_ = T.look(); S.append(o_[:, :pt_.BEAMS].copy()); T.move(B.normal(50, 2)*.1)
    if i_ > pt_.LOOKS: good_.append(np.allclose(o_[:, pt_.BEAMS:2*pt_.BEAMS], S[i_-pt_.LOOKS])); off_.append(np.allclose(o_[:, pt_.BEAMS:2*pt_.BEAMS], S[i_]))
check(f"its earlier picture is the one from {pt_.LOOKS} moves ago, even when it looks twice", all(good_), any(off_))

# 5. what it learns from and what it is tested on are different courses
a, b, c = set(range(100000, 100400)), set(range(50000, 50060)), {1000+s for s in range(2000, 2024)}; check("training, practice-exam and final-exam courses share none", not (a & b or a & c or b & c), not (a & set(range(100000, 100010))))
# 12. the speed rule: drive flat out, straight at one thing. It must stop short, close to where the hand-written driver's own sum says. Rule off: it hits
import sys as _s; _s.path.insert(0, "../Basic_Driver_1"); import driver as _hand
def _charge(rules):
    T = Trucks(use("numpy", 4), range(300, 304), 200, rough=False); T.rules = rules; T.hilly = T.hilly*0; T.crowd = 0.; T.px = T.px*0+9e3; T.steer = T.steer*0; T.want = T.want*0; T.v = T.v*0; T.pt = T.pt*0+1e9
    c, s = np.cos(T.h), np.sin(T.h); T.around = lambda: np.concatenate([np.stack([T.gx, T.gy, 0*T.gx+.12], -1)[:, None], np.full((200, 2, 3), 9e3, np.float32)], 1); T.gx, T.gy = T.x+6*c, T.y+6*s; T.gaps(); least = np.full(200, 9.); caps = []
    for _ in range(120): f = (T.gx-T.x)*c+(T.gy-T.y)*s; T.move(np.tile(np.float32([0, 1]), (200, 1))); T.hit = 0; caps.append((float(f[0]), float(T.cap[0]), float(T.v[0]))); least = np.minimum(least, T.room)      # f is where it was when the rule was asked
    return least, caps
try:
    a, caps = _charge(True); b, _ = _charge(False)
    top = lambda d: max(_hand.can_stop(max(0, d-.6), -.02, 2.025, .52), min(.45, _hand.can_stop(max(0, d-.42), -.02, 2.025, .52))); clear = lambda f: f-.58-.31-.12-.13
    inside = lambda C: [top(clear(f)-.21)-.02 <= c <= top(clear(f))+.02 for f, c, _ in C if 1.85 < f < 2.85]; near = inside(caps); off = inside(_)      # further off it may still swerve later, closer it may leave what it stands beside. .21: it looks every 20 cm
    check(f"the speed rule: charging one thing, 200 of 200 stop {a.min()*100:.0f} cm short, and {sum(near)} of {len(near)} allowed speeds agree with the hand-written driver's own sum", a.min() > .3 and a.max() < 1.2 and len(near) > 8 and all(near), b.min() > .3 or any(off))
except Exception as e: import traceback; traceback.print_exc(); check("the speed rule", False)
# 13. ground it has not seen: from a standstill, full lock must be refused and straight ahead allowed. The hand-written driver was measured at 0.13 to 0.39 m of clear path at full lock and about 2.4 straight
def _start(lock, wide):
    import practice_truck as p; old = p.SEEN0; p.SEEN0 = wide; T = Trucks(use("numpy", 5), range(300, 340), 400); T.things = T.things*0+9e3; T.px = T.px*0+9e3; T.v = T.v*0; T.rolled = T.rolled*0; T.steer = T.steer*0+lock*STEER; v = T.allowed(T.steer*0+lock*STEER); p.SEEN0 = old; return T.free, v
(lf, lv), (sf, sv), (cf, cv) = _start(1, SEEN0), _start(0, SEEN0), _start(1, 9.)
check(f"unseen ground: from a standstill, full lock has {lf.min():.1f} to {lf.max():.1f} m of path and may go {lv.max():.1f} m/s; straight ahead {sf.mean():.1f} m and at least {sv.min():.1f} m/s", lf.max() <= .41 and lv.max() == 0 and 1.8 < sf.mean() < 2.9 and sv.min() > .5, cf.max() <= .41)
print(f"{done-bad} of {done} checks passed"); sys.exit(bad > 0)
