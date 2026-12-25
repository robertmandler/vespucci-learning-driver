"""The final exam. The learned network drives our harder pretend truck (Basic_Driver_1: hills, rough dirt, lidar dots, the real stop gate), which it never trained on.
py -B score.py <net.npz> <first> <last> [strict|alone]
strict: the network picks the steering and a top speed. Every rule of the hand-written driver still decides whether and how fast it may go that way, and if it stands still 2 seconds the hand-written driver takes over until it is moving again.
alone: the network steers and picks the speed, no rules but the stop gate. Never for a real truck. It shows what the rules cost."""
import sys, json, time, math
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent.parent/"Basic_Driver_1")); sys.path.append(str(HERE))
import run; from run import *; import driver as hand
from test_courses import tell
from concurrent.futures import ProcessPoolExecutor
import practice_truck as pt
AIM = np.linspace(-pt.SPREAD, pt.SPREAD, pt.BEAMS); MARCH = np.arange(.05, pt.REACH, .05); FULL = hand.K1, hand.WISH; WISH2 = hand.B1[:, None]*.6*hand.BEND

class Learned(hand.Driver):
    """Uses the hand-written driver's map and sense of place, and the network's steering and speed."""
    def __init__(self, line, cones=(), top=2.2, net=None, guard=True, **k):
        super().__init__(line, cones, top=top, **k); self.p, self.guard = net, guard; self.last = np.zeros(2); self.st = self.stuck = 0.; self.eased = self.turns = 0
    def ask(self, feel, dt):
        """What the network wants: steer, speed."""
        P = np.stack([pt.EYE+MARCH[None]*np.cos(AIM)[:, None], MARCH[None]*np.sin(AIM)[:, None]], -1); u, v = self.cells(P); hit = self.bad[v, u]; d = np.where(hit.any(1), MARCH[hit.argmax(1)], pt.REACH)
        n = len(self.line); L = self.line[(self.k+np.round(np.array(pt.AHEAD)/self.gap).astype(int)) % n]-(self.x, self.y); c, s = math.cos(self.h), math.sin(self.h)
        x = np.r_[d/pt.REACH, feel["speed"]/pt.TOP, self.st/pt.STEER, feel["turn"], self.last, (L[:, 0]*c+L[:, 1]*s)/pt.REACH, (L[:, 1]*c-L[:, 0]*s)/pt.REACH]
        p = self.p; a = np.clip(np.tanh(np.tanh(x@p[0]+p[1])@p[2]+p[3])@p[4]+p[5], -1, 1); self.last = a; return float(a[0])*pt.STEER, float(a[1]+1)/2*pt.TOP
    def step(self, now, feel, lidar=None, camera=None, limit=9., behind=None):
        dt = 0. if self.now is None else now-self.now; mine = False
        if self.guard and hasattr(self, "bad") and not self.lost:                 # the map is one decision old here. It practised with that
            want = self.ask(feel, dt); mine = self.stuck < 2. and self.back is None
        if mine: k = math.tan(want[0])/hand.BASE; hand.K1 = np.full(189, k); hand.WISH = np.where(hand.S[None] < 1.7, k, WISH2)      # all 189 paths start with the network's turn, so the old rules judge that turn
        else: hand.K1, hand.WISH = FULL
        steer, speed = super().step(now, feel, lidar, camera, limit, behind); held = self.why.startswith(("finding", "lost"))
        if not self.guard and not held: want = self.ask(feel, dt); mine = True; speed = want[1]; steer = want[0]
        if mine and not held: self.eased += self.speed < want[1]-.05; speed = min(speed, want[1])
        self.turns += mine and not held; self.stuck = 0. if feel["speed"] > .3 or held else self.stuck+dt if speed < .12 or feel["speed"] < .08 else self.stuck
        self.st += (steer-self.st)*min(1, dt/.1); self.steer, self.speed = steer, speed; return steer, min(speed, limit)

def one(a):
    seed, path, guard, mount = a; z = np.load(path); net = [z[f"p{i}"].astype(float) for i in range(6)]; made = []
    class Mine(Learned):
        def __init__(self, line, cones=(), top=2.2, **k): super().__init__(line, cones, top=top, net=net, guard=guard, **k); made.append(self)
    run.Driver = Mine; rocks, hills = [0, 4, 6, 8][seed % 4], [.1, .25, .4][seed % 3]; T, D, L, R = run.course(seed, mount=mount, laps=1, rocks=rocks, hills=hills, top=2.2); R.pop("log")
    return dict(seed=seed, mount=mount, wanted=1, lap_m=round(L), rocks=rocks, hills=hills, eased=int(D.eased), network_drove=round(D.turns/max(1, sum(R['said'].values())), 2), closest_in=round(T.close/.0254, 1), **R)
if __name__ == "__main__":
    path, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); how = sys.argv[4] if len(sys.argv) > 4 else "strict"; t = time.time()
    with ProcessPoolExecutor(4) as p: R = list(p.map(one, [(s, path, how == "strict", "layout 5") for s in range(a, b)]))
    tell(f"{Path(path).stem}, {how}", R); json.dump(R, open(HERE.parent/f"results/{Path(path).stem}_{how}_{a}_{b}.json", "w"), indent=0, default=float); print("took", round(time.time()-t))
