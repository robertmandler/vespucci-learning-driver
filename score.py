"""The final exam. The learned network drives our harder pretend truck (Basic_Driver_1: hills, rough dirt, lidar dots, the real stop gate), which it never trained on.
py -B score.py <net.npz> <first> <last> [strict|helped|alone|hand] [people]
hand: the hand-written driver, for comparison. people: every few seconds somebody walks across the course ahead.
strict: the network picks the steering and a top speed. Every rule of the hand-written driver still decides whether and how fast it may go that way, and if it stands still 2 seconds the hand-written driver takes over until it is moving again.
helped: strict, and when the rules refuse the way it wants to turn because that ground is unseen, its wheels come straighter a step at a time until the rules let it go. The rules do not change.
alone: the network steers and picks the speed, no rules but the stop gate. Never for a real truck. It shows what the rules cost."""
import sys, json, time, math
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent/"Basic_Driver_1")); sys.path.append(str(HERE))
import run; from run import *; import driver as hand
from test_courses import tell
from concurrent.futures import ProcessPoolExecutor
import practice_truck as pt
AIM = np.linspace(-pt.SPREAD, pt.SPREAD, pt.BEAMS); MARCH = np.arange(.05, pt.REACH, .05); FULL = hand.K1, hand.WISH; WISH2 = hand.B1[:, None]*.6*hand.BEND

class Learned(hand.Driver):
    """Uses the hand-written driver's map and sense of place, and the network's steering and speed."""
    def __init__(self, line, cones=(), top=2.2, net=None, guard=True, helped=False, **k):
        self.helped, self.soft = helped, 1.; super().__init__(line, cones, top=top, **k); self.p, self.guard = net, guard; self.last = np.zeros(2); self.before = None; self.st = self.stuck = 0.; self.eased = self.turns = 0
    def ask(self, feel, dt):
        """What the network wants: steer, speed."""
        P = np.stack([pt.EYE+MARCH[None]*np.cos(AIM)[:, None], MARCH[None]*np.sin(AIM)[:, None]], -1); u, v = self.cells(P); hit = self.bad[v, u]; d = np.where(hit.any(1), MARCH[hit.argmax(1)], pt.REACH)
        n = len(self.line); L = self.line[(self.k+np.round(np.array(pt.AHEAD)/self.gap).astype(int)) % n]-(self.x, self.y); c, s = math.cos(self.h), math.sin(self.h)
        d = d.astype(float); self.before = (self.before or [d]*pt.LOOKS)+[d]; old = self.before[-1-pt.LOOKS]; self.before = self.before[-pt.LOOKS:]; Q = self.line[(self.k+np.round(np.array(pt.AHEAD)/self.gap).astype(int)+1) % n]-(self.x, self.y); w = lambda V: self.cells(np.c_[V[:, 0]*c+V[:, 1]*s, -V[:, 0]*s+V[:, 1]*c]); (u0, v0), (u1, v1) = w(2*L-Q), w(2*Q-L); climb = np.clip(np.nan_to_num((self.land[v1, u1]-self.land[v0, u0])/(3*np.hypot(*(Q-L).T))), -.35, .35)      # how steep the line is there, from the map. Not seen yet counts as flat
        x = np.r_[d/pt.REACH, old/pt.REACH, feel["speed"]/pt.TOP, self.st/pt.STEER, feel["turn"], self.last, (L[:, 0]*c+L[:, 1]*s)/pt.REACH, (L[:, 1]*c-L[:, 0]*s)/pt.REACH, 4*feel["pitch"], 4*climb]
        p = self.p; a = np.clip(np.tanh(np.tanh(x@p[0]+p[1])@p[2]+p[3])@p[4]+p[5], -1, 1); self.last = a; return float(a[0])*pt.STEER, float(a[1]+1)/2*pt.TOP
    def step(self, now, feel, lidar=None, camera=None, limit=9., behind=None):
        dt = 0. if self.now is None else now-self.now; mine = False
        if self.guard and hasattr(self, "bad") and not self.lost:                 # the map is one decision old here. It practised with that
            want = self.ask(feel, dt); mine = self.stuck < 2. and self.back is None
        if mine: k = math.tan(want[0])/hand.BASE*self.soft; hand.K1 = np.full(189, k); hand.WISH = np.where(hand.S[None] < 1.7, k, WISH2)      # all 189 paths start with the network's turn, so the old rules judge that turn
        else: hand.K1, hand.WISH = FULL
        steer, speed = super().step(now, feel, lidar, camera, limit, behind); held = self.why.startswith(("finding", "lost"))
        if self.helped: self.soft = max(0., self.soft-.2) if self.why.startswith("can not see") else min(1., self.soft+.04)
        if not self.guard and not held: want = self.ask(feel, dt); mine = True; speed = want[1]; steer = want[0]
        if mine and not held: self.eased += self.speed < want[1]-.05; speed = min(speed, want[1])
        self.turns += mine and not held; self.stuck = 0. if feel["speed"] > .3 or held else self.stuck+dt if speed < .12 or feel["speed"] < .08 else self.stuck
        self.st += (steer-self.st)*min(1, dt/.1); self.steer, self.speed = steer, speed; return steer, min(speed, limit)

class Crossing:
    """Sends somebody across the course 9 to 20 ft ahead every few seconds, the same way for every driver."""
    def __init__(self, seed): self.r = np.random.default_rng(seed+77000); self.next = 4.; self.sent = 0
    def __call__(self, T, D):
        W = T.w.people; W[:] = [p for p in W if T.t < p["gone"]]
        for p in W:                                                                # nobody walks through a truck: within 18 in of it they turn back
            dx, dy = p["x"]-T.x, p["y"]-T.y; c, s = math.cos(T.yaw), math.sin(T.yaw); f, l = dx*c+dy*s, -dx*s+dy*c; mid = (pt.NOSE+pt.TAIL)/2; g = math.hypot(max(abs(f-mid)-(pt.NOSE-pt.TAIL)/2, 0), max(abs(l)-pt.HALF_W, 0))-p["r"]
            if g < .45 and p["vx"]*(T.x+mid*c-p["x"])+p["vy"]*(T.y+mid*s-p["y"]) > 0: p["vx"], p["vy"] = -p["vx"], -p["vy"]
        if T.t < self.next or W or abs(T.v) < .3: return                        # one person at a time, and only while it is rolling. The first try sent the next before the last was gone, and no driver could finish
        r = self.r;  n = len(D.line); k = int(np.hypot(*(D.line-(T.x, T.y)).T).argmin()); q = D.line[(k+int(r.uniform(2.8, 6.)/D.gap)) % n]; a, far, v, m = r.uniform(0, 6.283), r.uniform(2., 3.), r.uniform(.7, 1.6), r.uniform(-.3, .3)
        x, y = q[0]+far*math.cos(a), q[1]+far*math.sin(a)
        if math.hypot(x-T.x, y-T.y) > 2.2: self.next = T.t+2*far/v+r.uniform(4, 9); W.append(dict(x=x, y=y, vx=-v*math.cos(a+m), vy=-v*math.sin(a+m), r=.25, h=1.7, sight=pt.REACH*3, gone=T.t+2*far/v)); self.sent += 1

def one(a):
    seed, path, how, mount, people = a; made = []; net = None
    if how != "hand": z = np.load(path); net = [z[f"p{i}"].astype(float) for i in range(6)]
    class Mine(Learned):
        def __init__(self, line, cones=(), top=2.2, **k): super().__init__(line, cones, top=top, net=net, guard=how in ("strict", "helped"), helped=how == "helped", **k); made.append(self)
    run.Driver = hand.Driver if how == "hand" else Mine; W = Crossing(seed) if people else None; rocks, hills = [0, 4, 6, 8][seed % 4], [.1, .25, .4][seed % 3]; T, D, L, R = run.course(seed, mount=mount, laps=1, rocks=rocks, hills=hills, top=2.2, watch=W, patience=40. if people else 12., seconds=240. if people else None); R.pop("log")
    return dict(seed=seed, mount=mount, wanted=1, lap_m=round(L), rocks=rocks, hills=hills, people=W.sent if W else 0, person_in=round(T.near/.0254, 1), rolling_into_person=sum(h[1] == "person" for h in T.hits), network_drove=round(getattr(D, "turns", 0)/max(1, sum(R["said"].values())), 2), closest_in=round(T.close/.0254, 1), **R)
if __name__ == "__main__":
    path, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); how = sys.argv[4] if len(sys.argv) > 4 else "strict"; people = "people" in sys.argv[5:]; t = time.time(); name = "hand" if how == "hand" else f"{Path(path).stem}_{how}"
    with ProcessPoolExecutor(3) as p: R = list(p.map(one, [(s, path, how, "layout 5", people) for s in range(a, b)]))
    tell(name+(", people about" if people else ""), R); print("people sent", sum(r["people"] for r in R), " rolled into", sum(r["rolling_into_person"] > 0 for r in R)); json.dump(R, open(HERE/f"results/{name}{"_people" if people else ""}_{a}_{b}.json", "w"), indent=0, default=float); print("took", round(time.time()-t))
