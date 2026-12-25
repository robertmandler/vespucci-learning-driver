"""Vespucci practice truck: thousands of simple pretend trucks driving at once, so a small network can learn to drive.
Written from scratch for this truck. Sizes come from our own drawing and our own pretend truck (Basic_Driver_1).
Runs the same on numpy (laptop) and torch (a big graphics card): `use("numpy")` or `use("torch")`.
x is forward from the rear axle, y is left. Metres, seconds, radians. Version 2: hills, and people walking across.
Version 1 (flat, nobody about) is kept in v1_flat_ground.
Version 3: the speed rule of our hand-written driver is in force here too. Without it the network learned to aim closer past things than the rule allows, and in the real test it stood waiting. The one before is in before_the_rules."""
import math
import numpy as np

# ---- the truck (Basic_Driver_1/pretend_truck.py, same numbers) ----
IN = .0254
BASE, HALF_W, NOSE, TAIL = 20.9*IN, 21.3*IN/2, 28.5*IN, -5.8*IN
STEER = math.radians(22)            # the most the driver may ask for. The front wheels rub at about 24
TOP = 2.2                           # m/s, about 5 mph, the same as the hand-written driver's test
RATE, SUB = 12, 4                   # decisions a second, and small moves between them
# ---- what the driver is told ----
BEAMS, SPREAD, REACH, EYE = 32, math.radians(105), 8., .45      # clear distance in 32 directions, from a point 18 in ahead of the rear axle
AHEAD = (1., 2., 3., 4.5, 6., 8.)   # points on the course line this far ahead
SEES = 2*BEAMS+5+2*len(AHEAD)+1+len(AHEAD)      # 88 numbers in: beams now and one decision ago, itself, the line, its own tilt, and how steep the line is ahead
DOES = 2                            # steer and speed out
LANE = 1.45                         # m either side of the line. The cones stand at 1.7
LIMIT = 45                          # s for one try
CROWD = .4                          # chance that each of them is there. It was .65: far busier than the real test
WALKERS, BODY = 2, .28              # people near each truck, and how wide one is (radius)
STEEP = .24                         # the steepest hills, rise over run, about 13 degrees

# ---- the speed rule, same numbers as Basic_Driver_1/driver.py ----
BEND, ROUND, FEET = math.tan(STEER)/BASE, .31, (0., .58)            # sharpest turn; the truck as circles
KEEP, BERTH, PACE, WALK = .08+.05, .9, .2, 1.3                      # room it keeps (.05 is the smear of its map), extra room round a person, m between places it looks at, and 3 mph when somebody is about
SOFT, REACT, ROOM, CREEP, SIDE = .75*2.7, .52, .60, .42, 2.5        # braking it counts on, s before it slows, m left over, m left over at a creep, sideways m/s2
SEEN0, SEEN, SEEN_AFTER, SEES_TO = .35, (.5, 1.3), 2., (2.2, 3.6)          # ground it trusts, measured on Basic_Driver_1 on 6 courses, 24 Dec 2026: m to each side from a standstill, m to each side once it has rolled 2 m, and how far ahead

class Numpy:
    name = "numpy"; xp = np; bool = np.bool_
    def __init__(self, seed=0): self.r = np.random.default_rng(seed)
    def arr(self, a): return np.asarray(a, np.float32)
    def ints(self, a): return np.asarray(a, np.int64)
    def zeros(self, *s): return np.zeros(s, np.float32)
    def uniform(self, lo, hi, *s): return self.r.random(s, np.float32)*(hi-lo)+lo
    def normal(self, *s): return self.r.standard_normal(s, np.float32)
    def pick(self, n, *s): return self.r.integers(0, n, s)
    def shuffle(self, n): return self.r.permutation(n)
    def out(self, a): return np.asarray(a)

class Torch:
    name = "torch"
    def __init__(self, seed=0, device=None):
        import torch
        self.xp = torch; self.d = device or ("cuda" if torch.cuda.is_available() else "cpu"); torch.set_grad_enabled(False)
        self.g = torch.Generator(self.d); self.g.manual_seed(seed); self.bool = torch.bool
    def arr(self, a): return self.xp.as_tensor(np.asarray(a, np.float32), device=self.d)
    def ints(self, a): return self.xp.as_tensor(np.asarray(a, np.int64), device=self.d)
    def zeros(self, *s): return self.xp.zeros(s, device=self.d)
    def uniform(self, lo, hi, *s): return self.xp.rand(s, device=self.d, generator=self.g)*(hi-lo)+lo
    def normal(self, *s): return self.xp.randn(s, device=self.d, generator=self.g)
    def pick(self, n, *s): return self.xp.randint(0, n, s, device=self.d, generator=self.g)
    def shuffle(self, n): return self.xp.randperm(n, device=self.d, generator=self.g)
    def out(self, a): return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)

def use(name, seed=0): return Numpy(seed) if name == "numpy" else Torch(seed)

def course(seed, gap=.25, half=1.7, step=3.):
    """One closed loop: the line down the middle, and the round things to keep off (cones both sides, and up to 8 rocks)."""
    r = np.random.default_rng(seed); a = np.linspace(0, 2*np.pi, 721)[:-1]; R = r.uniform(8., 13.)
    while True:
        k = R*(1+sum(r.uniform(-w, w)*np.cos(m*a+r.uniform(0, 6.3)) for m, w in ((2, .18), (3, .10), (4, .05), (5, .03))))
        P = np.c_[k*np.cos(a), k*np.sin(a)]; d = np.roll(P, -1, 0)-np.roll(P, 1, 0); s = np.hypot(*d.T)/2
        if np.abs(np.gradient(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))/s)[5:-5].max() < 1/3.5: break
    if r.random() < .5: P = P[::-1]                                              # half the loops go the other way round
    Q = np.r_[P, P[:1]]; L = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]; at = lambda q: np.c_[np.interp(q % L[-1], L, Q[:, 0]), np.interp(q % L[-1], L, Q[:, 1])]
    n = int(L[-1]/gap); line = at(np.arange(n)*L[-1]/n); m = int(L[-1]/step); q = np.arange(m)*L[-1]/m
    T = at(q+.1)-at(q-.1); T /= np.hypot(*T.T)[:, None]; N = np.c_[-T[:, 1], T[:, 0]]; things = [np.c_[at(q)+N*half, np.full(m, .13)], np.c_[at(q)-N*half, np.full(m, .13)]]
    rocks = int(r.integers(0, 9))
    for f in (np.arange(rocks)+.5+r.uniform(-.2, .2, rocks))/max(rocks, 1):
        p = at(np.array([f*L[-1]]))[0]; t = at(np.array([f*L[-1]+.1]))[0]-p; t /= np.hypot(*t); o = r.uniform(-.9, .9); things.append(np.array([[p[0]-t[1]*o, p[1]+t[0]*o, r.uniform(.12, .32)]]))
    return line, np.concatenate(things)

LOOKS = 5                                                                      # it compares now with this many looks back, .4 s: a walker has moved about 20 in by then, well clear of the noise
class Trucks:
    """n trucks, each on one of the courses. look() gives what each driver is told, move() takes what each driver wants."""
    def __init__(self, B, seeds, n, rough=True):
        self.B, self.n, self.rough = B, n, rough; self.crowd = CROWD; self.rules = True; self.cost = 10.; self.fresh_look = None; C = [course(s) for s in seeds]; self.m = len(C)
        A, K = max(len(l) for l, _ in C), max(len(t) for _, t in C)
        line, things = np.zeros((self.m, A, 2)), np.full((self.m, K, 3), 1e4); things[:, :, 2] = .1
        for i, (l, t) in enumerate(C): line[i] = l[np.arange(A) % len(l)]; things[i, :len(t)] = t
        self.line, self.things, self.len = B.arr(line), B.arr(things), B.ints([len(l) for l, _ in C])
        self.gap = B.arr([np.hypot(*np.diff(l, axis=0).T).mean() for l, _ in C]); self.on = B.pick(self.m, n)
        self.aim = B.arr(np.linspace(-SPREAD, SPREAD, BEAMS)); self.ahead = B.arr(AHEAD)
        self.wave = B.arr(np.concatenate([(lambda r, a: np.stack([r.uniform(.25, .7, 4)*np.cos(a), r.uniform(.25, .7, 4)*np.sin(a), r.uniform(0, 6.3, 4)], -1)[None])(np.random.default_rng(s+7), np.random.default_rng(s+8).uniform(0, 6.3, 4)) for s in seeds])); self.hilly = B.arr([np.random.default_rng(s+9).uniform(0, STEEP) for s in seeds])       # every course has its own hills
        self.px, self.py, self.pu, self.pv, self.pt = [B.zeros(n, WALKERS) for _ in range(5)]; z = lambda: B.zeros(n); self.x, self.y, self.h, self.v, self.steer, self.want, self.t, self.went = [z() for _ in range(8)]; self.k = B.ints(np.zeros(n)); self.last = B.zeros(n, 2)
        self.brake, self.push, self.lag, self.slew, self.slide, self.ex, self.ey, self.eh, self.rolled, self.sees_to, self.see_l, self.see_r, self.wait = [z() for _ in range(13)]; self.old = B.zeros(n, BEAMS); self.told = B.zeros(n, LOOKS, BEAMS)
        self.start(B.arr(np.ones(n)) > 0)
    def grade(self, x, y):
        """Which way the ground rises, and how steeply, at each place. x and y: trucks by places."""
        xp = self.B.xp; w = self.wave[self.on]; q = xp.cos(x[:, :, None]*w[:, None, :, 0]+y[:, :, None]*w[:, None, :, 1]+w[:, None, :, 2]); k = xp.sqrt(w[:, :, 0]**2+w[:, :, 1]**2); s = (self.hilly[self.on]*.55)[:, None]
        return (q*(w[:, :, 0]/k)[:, None]).sum(-1)*s, (q*(w[:, :, 1]/k)[:, None]).sum(-1)*s
    def tilt(self):
        """Nose up is more than zero, radians."""
        xp = self.B.xp; a, b = self.grade(self.x[:, None], self.y[:, None]); return xp.arctan(a[:, 0]*xp.cos(self.h)+b[:, 0]*xp.sin(self.h))
    def walk_in(self, who):
        """Send a new person across the course somewhere ahead. who: trucks by people."""
        B, xp, n = self.B, self.B.xp, self.n; L = self.len[self.on]; j = (self.k[:, None]+B.pick(26, n, WALKERS)+10) % L[:, None]
        q = self.line[self.on[:, None], j]; a, far, v = B.uniform(0, 6.2832, n, WALKERS), B.uniform(1.8, 4.5, n, WALKERS), B.uniform(.4, 1.6, n, WALKERS); m = B.uniform(-.8, .8, n, WALKERS)
        x, y = q[:, :, 0]+far*xp.cos(a), q[:, :, 1]+far*xp.sin(a); u, w = -v*xp.cos(a+.3*m), -v*xp.sin(a+.3*m); near = xp.hypot(x-self.x[:, None], y-self.y[:, None]) < 2.2; away = B.uniform(0, 1, n, WALKERS) > self.crowd     # at the usual .4, a third of the time there is nobody
        x = xp.where(near | away, 0*x+9e3, x); self.px, self.py, self.pu, self.pv, self.pt = [xp.where(who, new, old) for new, old in ((x, self.px), (y, self.py), (u, self.pu), (w, self.pv), (B.uniform(4., 12., n, WALKERS), self.pt))]
    def start(self, who):
        """Put the trucks marked in `who` down somewhere new, each with its own quirks."""
        B, xp, n = self.B, self.B.xp, self.n; w = lambda new, old: xp.where(who, new, old)
        self.on = w(B.pick(self.m, n), self.on); L = self.len[self.on]; k = B.pick(10**6, n) % L; self.k = w(k, self.k)
        p, q = self.line[self.on, self.k], self.line[self.on, (self.k+1) % L]; h = xp.atan2(q[:, 1]-p[:, 1], q[:, 0]-p[:, 0]); o = B.uniform(-.45, .45, n)
        self.x, self.y = w(p[:, 0]-xp.sin(h)*o, self.x), w(p[:, 1]+xp.cos(h)*o, self.y); self.h = w(h+B.uniform(-.25, .25, n), self.h); self.v = w(B.uniform(0, 1.8, n)*(B.uniform(0, 1, n) > .4), self.v)
        for q in ("steer", "want", "t", "went"): setattr(self, q, w(B.zeros(n), getattr(self, q)))
        turned = B.uniform(-1, 1, n)*STEER*(B.uniform(0, 1, n) < .3); self.steer, self.want = w(turned, self.steer), w(turned, self.want)      # now and then it starts with its wheels turned, so it learns to straighten them
        self.rolled = w(SEEN_AFTER*(self.v > 0), self.rolled); self.sees_to = w(B.uniform(*SEES_TO, n), self.sees_to); self.see_l, self.see_r = w(B.uniform(*SEEN, n), self.see_l), w(B.uniform(*SEEN, n), self.see_r); self.wait = w(B.uniform(0, 2.2, n)*(self.v == 0), self.wait)      # one set down already rolling has seen the ground around it
        self.last = xp.where(who[:, None], B.zeros(n, 2), self.last); R = 1. if self.rough else 0.; f = lambda mid, off: mid+R*B.uniform(-off, off, n)
        self.brake, self.push, self.lag, self.slew, self.slide = w(f(2.6, .6), self.brake), w(f(2., .6), self.push), w(f(.10, .05), self.lag), w(f(2.6, .8), self.slew), w(f(.94, .07), self.slide)     # none of these is measured on a real truck yet, so each truck gets a different one
        self.ex, self.ey, self.eh = w(f(0, .15), self.ex), w(f(0, .15), self.ey), w(f(0, .03), self.eh)         # it never knows exactly where it is
        self.walk_in(who[:, None] & (self.px == self.px)); g = self.gaps(); bad = who & (g < .15); self.v = xp.where(bad, B.zeros(n), self.v); seen = self.clear(); self.old = xp.where(who[:, None], seen, self.old); self.told = xp.where(who[:, None, None], seen[:, None], self.told); self.dead = bad     # set down on a rock: that try ends at once and does not count
    def around(self): xp = self.B.xp; return xp.concatenate([self.things[self.on], xp.stack([self.px, self.py, 0*self.px+BODY], -1)], 1)
    def gaps(self):
        """Room between the truck's outline and the nearest thing. The nearest person goes in self.person."""
        xp = self.B.xp; T = self.around(); dx, dy = T[:, :, 0]-self.x[:, None], T[:, :, 1]-self.y[:, None]; c, s = xp.cos(self.h)[:, None], xp.sin(self.h)[:, None]
        f, l = dx*c+dy*s, -dx*s+dy*c; a = xp.clip(xp.abs(f-(NOSE+TAIL)/2)-(NOSE-TAIL)/2, 0, None); b = xp.clip(xp.abs(l)-HALF_W, 0, None); d = xp.sqrt(a*a+b*b)-T[:, :, 2]; self.each = d[:, -WALKERS:]; self.person = xp.amin(self.each, axis=1); return xp.amin(d[:, :-WALKERS], axis=1)
    def clear(self):
        """How far it is clear along each beam."""
        xp = self.B.xp; T = self.around(); c, s = xp.cos(self.h), xp.sin(self.h); dx, dy = T[:, :, 0]-(self.x+EYE*c)[:, None], T[:, :, 1]-(self.y+EYE*s)[:, None]
        a = self.h[:, None]+self.aim[None]; C, S = xp.cos(a)[:, :, None], xp.sin(a)[:, :, None]; f, l = dx[:, None]*C+dy[:, None]*S, dy[:, None]*C-dx[:, None]*S; q = T[:, None, :, 2]**2-l*l
        d = xp.where((q > 0) & (f > 0), f-xp.sqrt(xp.clip(q, 0, None)), REACH+0*f); return xp.clip(xp.amin(d, axis=2), 0, REACH)
    def look(self):
        """The 88 numbers. Things look a little off, a beam now and then sees nothing, and the picture is sometimes one decision old."""
        B, xp, n = self.B, self.B.xp, self.n; now = self.clear(); d = now
        before = self.told[:, 0]
        if self.rough: d = xp.where(B.uniform(0, 1, n)[:, None] < .4, self.old, now); d = d*(1+.02*B.normal(n, BEAMS))+.04*B.normal(n, BEAMS); d = xp.where(B.uniform(0, 1, n, BEAMS) < .03, REACH+0*d, d)
        d = xp.clip(d, 0, REACH); self.fresh_look = (now, d); L = self.len[self.on]; j = (self.k[:, None]+(self.ahead[None]/self.gap[self.on][:, None]).round().astype(np.int64) if B.name == "numpy" else self.k[:, None]+(self.ahead[None]/self.gap[self.on][:, None]).round().long()) % L[:, None]
        P = self.line[self.on[:, None], j]; h = self.h+self.eh; c, s = xp.cos(h)[:, None], xp.sin(h)[:, None]; dx, dy = P[:, :, 0]-(self.x+self.ex)[:, None], P[:, :, 1]-(self.y+self.ey)[:, None]
        ga, gb = self.grade(P[:, :, 0], P[:, :, 1]); Q = self.line[self.on[:, None], (j+1) % L[:, None]]; tx, ty = Q[:, :, 0]-P[:, :, 0], Q[:, :, 1]-P[:, :, 1]; climb = (ga*tx+gb*ty)/(xp.hypot(tx, ty)+1e-6); climb = climb+(.03*B.normal(n, len(AHEAD)) if self.rough else 0*climb); tip = self.tilt()+(.01*B.normal(n) if self.rough else 0*self.v)
        turn = self.v*xp.tan(self.steer)/BASE*self.slide; me = xp.stack([self.v/TOP, self.steer/STEER, turn, self.last[:, 0], self.last[:, 1]], -1)
        return xp.concatenate([d/REACH, before/REACH, me, (dx*c+dy*s)/REACH, (dy*c-dx*s)/REACH, 4*tip[:, None], 4*climb], -1)
    def allowed(self, steer):
        """The fastest the old rules let it go with the wheels asked to turn this way: slow enough to stop short of anything in its path, with room to spare."""
        B, xp = self.B, self.B.xp; T = self.around(); c, s = xp.cos(self.h)[:, None], xp.sin(self.h)[:, None]; dx, dy = T[:, :, 0]-self.x[:, None], T[:, :, 1]-self.y[:, None]; f, l = dx*c+dy*s, -dx*s+dy*c
        big = T[:, :, 2]+ROUND+0*f; big = xp.concatenate([big[:, :-WALKERS], big[:, -WALKERS:]+BERTH], 1); S = B.arr(np.arange(1, 17)*PACE); now = xp.tan(self.steer)/BASE; ask = xp.tan(steer)/BASE
        g = xp.clip((S[None]-.18*self.v[:, None])/xp.clip(.30*self.v, .05, None)[:, None], 0, 1); free = tight = None; room0 = None; part = xp.clip(self.rolled/SEEN_AFTER, 0, 1); wl, wr = (SEEN0+(self.see_l-SEEN0)*part)[:, None], (SEEN0+(self.see_r-SEEN0)*part)[:, None]
        for F in FEET: q = xp.amin(xp.sqrt((f-F)**2+l*l)-big, axis=1); room0 = q if room0 is None else xp.minimum(room0, q)
        for later in (-.6, 0., .6):                                              # after 1.7 m it may turn another way
            k = now[:, None]+(xp.where(S[None] < 1.7, ask[:, None], 0*ask[:, None]+later*BEND)-now[:, None])*g; h = xp.cumsum(k, 1)*PACE; ch, sh = xp.cos(h), xp.sin(h); X, Y = xp.cumsum(ch, 1)*PACE, xp.cumsum(sh, 1)*PACE; room = None
            for F in FEET: q = xp.amin(xp.sqrt((f[:, None]-(X+F*ch)[:, :, None])**2+(l[:, None]-(Y+F*sh)[:, :, None])**2)-big[:, None], axis=2); room = q if room is None else xp.minimum(room, q)
            dark = 0*room > 1
            for F in FEET: dark = dark | (Y+F*sh > wl) | (-Y-F*sh > wr) | (X+F*ch > self.sees_to[:, None])      # ground it has not seen is not clear
            hit = room < KEEP; beside = room[:, :3] < xp.clip(room0-.02, None, .02)[:, None]; hit = xp.concatenate([hit[:, :3] & beside, hit[:, 3:]], 1) | dark      # beside something already: may leave, may not get closer
            block = xp.cumsum(hit*1., 1) > 0; d = (~block*1.).sum(1)*PACE; d = xp.where(block[:, -1], d, d+3.); t = xp.amin(xp.where(block, 9.+0*room, room), axis=1)
            if free is None: free, tight = d, t
            else: better = d > free; free, tight = xp.where(better, d, free), xp.where(better, t, tight)
        slope = xp.sin(self.tilt()-.02); b = xp.clip(SOFT+xp.clip(9.81*slope, None, 0), .35, None); stop = lambda d: xp.clip(b*(-REACT+xp.sqrt(REACT*REACT+2*xp.clip(d, 0, None)/b)), 0, None)
        v = xp.maximum(stop(free-ROOM), xp.clip(stop(free-CREEP), None, .45)); v = xp.minimum(v, xp.sqrt(SIDE/xp.clip(xp.abs(ask), .05, None))); v = xp.minimum(v, xp.clip((tight-.08)/.07, .5, None))
        px, py = f[:, -WALKERS:], l[:, -WALKERS:]; about = ((px > -.5) & (xp.hypot(px, py) < 9)).any(1); v = xp.where(about, xp.clip(v, None, WALK), v); v = xp.where(room0 < .08, xp.clip(v, None, .5), v); self.free = free; return xp.where(v < .12, 0*v, v)
    def move(self, a):
        """a: steer and speed, each -1 to 1. Returns the reward, and which tries ended (touched something, left the lane, out of time)."""
        B, xp = self.B, self.B.xp; a = xp.clip(a, -1, 1)
        if self.fresh_look: self.old = self.fresh_look[0]; self.told = xp.concatenate([self.told[:, 1:], self.fresh_look[1][:, None]], 1); self.fresh_look = None      # looking twice must not make time pass: only moving does
        steer, speed = a[:, 0]*STEER, (a[:, 1]+1)/2*TOP; dt = 1/RATE/SUB; self.cap = self.allowed(steer) if self.rules else speed*0+9.; self.cap = xp.where(self.t < self.wait, 0*self.cap, self.cap) if self.rules else self.cap; speed = xp.minimum(speed, self.cap);      # it first stands a moment to find its markers
        hill = 9.81*xp.sin(self.tilt())
        for _ in range(SUB):                                                     # downhill, much of the braking goes into holding it back
            self.want = self.want+(steer-self.want)*xp.clip(dt/self.lag, 0, 1); self.steer = self.steer+xp.clip(self.want-self.steer, -self.slew*dt, self.slew*dt)
            self.v = xp.clip(self.v+xp.maximum(xp.minimum(4*(speed-self.v), self.push-.5*hill), -self.brake-hill)*dt, 0, None); self.h = self.h+self.v*xp.tan(self.steer)/BASE*self.slide*dt; self.x = self.x+self.v*xp.cos(self.h)*dt; self.y = self.y+self.v*xp.sin(self.h)*dt
        self.px, self.py, self.pt = self.px+self.pu/RATE, self.py+self.pv/RATE, self.pt-1/RATE; L = self.len[self.on]; W = self.B.ints(np.arange(-3, 6)); j = (self.k[:, None]+W[None]) % L[:, None]; P = self.line[self.on[:, None], j]; d = xp.hypot(P[:, :, 0]-self.x[:, None], P[:, :, 1]-self.y[:, None]); b = xp.argmin(d, axis=1); i = self.B.ints(np.arange(self.n))
        p, q = P[i, b], self.line[self.on, (j[i, b]+1) % L]; tx, ty = q[:, 0]-p[:, 0], q[:, 1]-p[:, 1]; g = xp.hypot(tx, ty)+1e-6; off = (-(self.x-p[:, 0])*ty+(self.y-p[:, 1])*tx)/g; along = ((self.x-p[:, 0])*tx+(self.y-p[:, 1])*ty)/g
        was = getattr(self, "along", along*0); step = (W[b])*self.gap[self.on]+along-was; self.k = j[i, b]; self.along = along; fresh = self.t == 0; step = xp.where(fresh, self.v/RATE, step)
        room = self.gaps(); near = self.person; m = (NOSE+TAIL)/2; back = (self.each < .45) & (self.pu*(self.x+m*xp.cos(self.h)-self.px.T).T+self.pv*(self.y+m*xp.sin(self.h)-self.py.T).T > 0); self.pu, self.pv = xp.where(back, -self.pu, self.pu), xp.where(back, -self.pv, self.pv); met = (near <= 0) & (self.v > .05); hit = (room <= 0) | met; self.walk_in((self.pt < 0) | ((near <= 0) & ~met)[:, None]); out = xp.abs(off) > LANE; self.t = self.t+1/RATE; self.rolled = self.rolled+self.v/RATE; late = self.t >= LIMIT; self.went = self.went+step
        # what it is paid for: getting along the course. What it pays for: touching, leaving, squeezing past, jerking the wheel, sitting still, hugging one side of the course
        r = 1.5*step-self.cost*(hit | out)-self.cost*met-1.*xp.clip(.8-near, 0, .8)*self.v/TOP-.5*xp.clip(.30-room, 0, .30)/.30*self.v/TOP-.05*xp.abs(a[:, 0]-self.last[:, 0])-.04*(self.v < .15)-.03*xp.abs(off)-.04*xp.abs(a[:, 0])*(self.v < .15)+(.03*xp.clip(self.free, 0, 3)/3 if self.rules else 0.)      # standing with its wheels turned costs, and so does aiming where there is little room
        self.last = a; self.room = room; self.off = off; end = hit | out | late | self.dead; return r*1., end, dict(person=met & ~self.dead, hit=hit & ~self.dead, out=out & ~hit & ~self.dead, late=late & ~hit & ~out, void=self.dead)
