"""Vespucci practice truck: thousands of simple pretend trucks driving at once, so a small network can learn to drive.
Written from scratch for this truck. Sizes come from our own drawing and our own pretend truck (Basic_Driver_1).
Runs the same on numpy (laptop) and torch (a big graphics card): `use("numpy")` or `use("torch")`.
x is forward from the rear axle, y is left. Metres, seconds, radians. Flat ground: hills are only in the harder test (score.py)."""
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
SEES = BEAMS+5+2*len(AHEAD)         # 49 numbers in
DOES = 2                            # steer and speed out
LANE = 1.45                         # m either side of the line. The cones stand at 1.7
LIMIT = 45                          # s for one try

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

class Trucks:
    """n trucks, each on one of the courses. look() gives what each driver is told, move() takes what each driver wants."""
    def __init__(self, B, seeds, n, rough=True):
        self.B, self.n, self.rough = B, n, rough; C = [course(s) for s in seeds]; self.m = len(C)
        A, K = max(len(l) for l, _ in C), max(len(t) for _, t in C)
        line, things = np.zeros((self.m, A, 2)), np.full((self.m, K, 3), 1e4); things[:, :, 2] = .1
        for i, (l, t) in enumerate(C): line[i] = l[np.arange(A) % len(l)]; things[i, :len(t)] = t
        self.line, self.things, self.len = B.arr(line), B.arr(things), B.ints([len(l) for l, _ in C])
        self.gap = B.arr([np.hypot(*np.diff(l, axis=0).T).mean() for l, _ in C]); self.on = B.pick(self.m, n)
        self.aim = B.arr(np.linspace(-SPREAD, SPREAD, BEAMS)); self.ahead = B.arr(AHEAD)
        z = lambda: B.zeros(n); self.x, self.y, self.h, self.v, self.steer, self.want, self.t, self.went = [z() for _ in range(8)]; self.k = B.ints(np.zeros(n)); self.last = B.zeros(n, 2)
        self.brake, self.push, self.lag, self.slew, self.slide, self.ex, self.ey, self.eh = [z() for _ in range(8)]; self.old = B.zeros(n, BEAMS)
        self.start(B.arr(np.ones(n)) > 0)
    def start(self, who):
        """Put the trucks marked in `who` down somewhere new, each with its own quirks."""
        B, xp, n = self.B, self.B.xp, self.n; w = lambda new, old: xp.where(who, new, old)
        self.on = w(B.pick(self.m, n), self.on); L = self.len[self.on]; k = B.pick(10**6, n) % L; self.k = w(k, self.k)
        p, q = self.line[self.on, self.k], self.line[self.on, (self.k+1) % L]; h = xp.atan2(q[:, 1]-p[:, 1], q[:, 0]-p[:, 0]); o = B.uniform(-.45, .45, n)
        self.x, self.y = w(p[:, 0]-xp.sin(h)*o, self.x), w(p[:, 1]+xp.cos(h)*o, self.y); self.h = w(h+B.uniform(-.25, .25, n), self.h); self.v = w(B.uniform(0, 1.8, n)*(B.uniform(0, 1, n) > .4), self.v)
        for q in ("steer", "want", "t", "went"): setattr(self, q, w(B.zeros(n), getattr(self, q)))
        self.last = xp.where(who[:, None], B.zeros(n, 2), self.last); R = 1. if self.rough else 0.; f = lambda mid, off: mid+R*B.uniform(-off, off, n)
        self.brake, self.push, self.lag, self.slew, self.slide = w(f(2.6, .6), self.brake), w(f(2., .6), self.push), w(f(.10, .05), self.lag), w(f(2.6, .8), self.slew), w(f(.94, .07), self.slide)     # none of these is measured on a real truck yet, so each truck gets a different one
        self.ex, self.ey, self.eh = w(f(0, .15), self.ex), w(f(0, .15), self.ey), w(f(0, .03), self.eh)         # it never knows exactly where it is
        g = self.gaps(); bad = who & (g < .15); self.v = xp.where(bad, B.zeros(n), self.v); self.old = xp.where(who[:, None], self.clear(), self.old); self.dead = bad     # set down on a rock: that try ends at once and does not count
    def gaps(self):
        """Room between the truck's outline and the nearest thing."""
        xp = self.B.xp; T = self.things[self.on]; dx, dy = T[:, :, 0]-self.x[:, None], T[:, :, 1]-self.y[:, None]; c, s = xp.cos(self.h)[:, None], xp.sin(self.h)[:, None]
        f, l = dx*c+dy*s, -dx*s+dy*c; a = xp.clip(xp.abs(f-(NOSE+TAIL)/2)-(NOSE-TAIL)/2, 0, None); b = xp.clip(xp.abs(l)-HALF_W, 0, None); return xp.amin(xp.sqrt(a*a+b*b)-T[:, :, 2], axis=1)
    def clear(self):
        """How far it is clear along each beam."""
        xp = self.B.xp; T = self.things[self.on]; c, s = xp.cos(self.h), xp.sin(self.h); dx, dy = T[:, :, 0]-(self.x+EYE*c)[:, None], T[:, :, 1]-(self.y+EYE*s)[:, None]
        a = self.h[:, None]+self.aim[None]; C, S = xp.cos(a)[:, :, None], xp.sin(a)[:, :, None]; f, l = dx[:, None]*C+dy[:, None]*S, dy[:, None]*C-dx[:, None]*S; q = T[:, None, :, 2]**2-l*l
        d = xp.where((q > 0) & (f > 0), f-xp.sqrt(xp.clip(q, 0, None)), REACH+0*f); return xp.clip(xp.amin(d, axis=2), 0, REACH)
    def look(self):
        """The 49 numbers. Things look a little off, a beam now and then sees nothing, and the picture is sometimes one decision old."""
        B, xp, n = self.B, self.B.xp, self.n; now = self.clear(); d = now
        if self.rough: d = xp.where(B.uniform(0, 1, n)[:, None] < .4, self.old, now); d = d*(1+.02*B.normal(n, BEAMS))+.04*B.normal(n, BEAMS); d = xp.where(B.uniform(0, 1, n, BEAMS) < .03, REACH+0*d, d)
        self.old = now; L = self.len[self.on]; j = (self.k[:, None]+(self.ahead[None]/self.gap[self.on][:, None]).round().astype(np.int64) if B.name == "numpy" else self.k[:, None]+(self.ahead[None]/self.gap[self.on][:, None]).round().long()) % L[:, None]
        P = self.line[self.on[:, None], j]; h = self.h+self.eh; c, s = xp.cos(h)[:, None], xp.sin(h)[:, None]; dx, dy = P[:, :, 0]-(self.x+self.ex)[:, None], P[:, :, 1]-(self.y+self.ey)[:, None]
        turn = self.v*xp.tan(self.steer)/BASE*self.slide; me = xp.stack([self.v/TOP, self.steer/STEER, turn, self.last[:, 0], self.last[:, 1]], -1)
        return xp.concatenate([xp.clip(d, 0, REACH)/REACH, me, (dx*c+dy*s)/REACH, (dy*c-dx*s)/REACH], -1)
    def move(self, a):
        """a: steer and speed, each -1 to 1. Returns the reward, and which tries ended (touched something, left the lane, out of time)."""
        B, xp = self.B, self.B.xp; a = xp.clip(a, -1, 1); steer, speed = a[:, 0]*STEER, (a[:, 1]+1)/2*TOP; dt = 1/RATE/SUB
        for _ in range(SUB):
            self.want = self.want+(steer-self.want)*xp.clip(dt/self.lag, 0, 1); self.steer = self.steer+xp.clip(self.want-self.steer, -self.slew*dt, self.slew*dt)
            self.v = xp.clip(self.v+xp.clip(4*(speed-self.v), -self.brake, self.push)*dt, 0, None); self.h = self.h+self.v*xp.tan(self.steer)/BASE*self.slide*dt; self.x = self.x+self.v*xp.cos(self.h)*dt; self.y = self.y+self.v*xp.sin(self.h)*dt
        L = self.len[self.on]; W = self.B.ints(np.arange(-3, 6)); j = (self.k[:, None]+W[None]) % L[:, None]; P = self.line[self.on[:, None], j]; d = xp.hypot(P[:, :, 0]-self.x[:, None], P[:, :, 1]-self.y[:, None]); b = xp.argmin(d, axis=1); i = self.B.ints(np.arange(self.n))
        p, q = P[i, b], self.line[self.on, (j[i, b]+1) % L]; tx, ty = q[:, 0]-p[:, 0], q[:, 1]-p[:, 1]; g = xp.hypot(tx, ty)+1e-6; off = (-(self.x-p[:, 0])*ty+(self.y-p[:, 1])*tx)/g; along = ((self.x-p[:, 0])*tx+(self.y-p[:, 1])*ty)/g
        was = getattr(self, "along", along*0); step = (W[b])*self.gap[self.on]+along-was; self.k = j[i, b]; self.along = along; fresh = self.t == 0; step = xp.where(fresh, self.v/RATE, step)
        room = self.gaps(); hit = room <= 0; out = xp.abs(off) > LANE; self.t = self.t+1/RATE; late = self.t >= LIMIT; self.went = self.went+step
        # what it is paid for: getting along the course. What it pays for: touching, leaving, squeezing past, jerking the wheel, sitting still
        r = step-20.*(hit | out)-.5*xp.clip(.30-room, 0, .30)/.30*self.v/TOP-.05*xp.abs(a[:, 0]-self.last[:, 0])-.02*(self.v < .15)
        self.last = a; self.room = room; self.off = off; end = hit | out | late | self.dead; return r*1., end, dict(hit=hit & ~self.dead, out=out & ~hit & ~self.dead, late=late & ~hit & ~out, void=self.dead)
