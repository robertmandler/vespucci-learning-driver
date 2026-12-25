"""Why does the hand-written driver stay put after somebody walked by? py -B stuck_look.py <course>"""
import sys, math; import numpy as np; from score import *
def look(seed):
    W = Crossing(seed); last = {}
    def watch(T, D):
        W(T, D); last.update(T=T, D=D)
    run.Driver = hand.Driver; T, D, L, R = run.course(seed, mount="layout 5", laps=1, rocks=[0, 4, 6, 8][seed % 4], hills=[.1, .25, .4][seed % 3], top=2.2, watch=watch, patience=40.)
    m = D.map; v, u = np.nonzero(D.bad); x, y = (u+m.i+.5)*hand.CELL-D.x, (v+m.j+.5)*hand.CELL-D.y; c, s = math.cos(D.h), math.sin(D.h); f, l = x*c+y*s, -x*s+y*c; k = (f > -.4) & (f < 2.2) & (np.abs(l) < 1.2)
    print("course", seed, D.why, " people still there", len(T.w.people), " off the line", round(float(np.hypot(*(D.line-(D.x, D.y)).T).min()), 2), "m  real room to a thing", round(float(np.min(np.hypot(*np.nonzero(T.w.bad)[::-1]*np.array([[T.w.cell]])-np.array([[T.x], [T.y]])))), 2) if False else "")
    real = lambda a, b: bool(T.w.bad[max(0, int((T.y+a*math.sin(T.yaw)+b*math.cos(T.yaw))/T.w.cell)-3):int((T.y+a*math.sin(T.yaw)+b*math.cos(T.yaw))/T.w.cell)+4, max(0, int((T.x+a*math.cos(T.yaw)-b*math.sin(T.yaw))/T.w.cell)-3):int((T.x+a*math.cos(T.yaw)-b*math.sin(T.yaw))/T.w.cell)+4].any())
    for i in np.argsort(f)[:0]: pass
    for q in np.flatnonzero(k)[:40]: print(f"  bad spot {f[q]:.2f} ahead {l[q]:+.2f} left  last seen {D.now-m.t[v[q], u[q]]:.1f} s ago  walker {D.now-m.walk[v[q], u[q]]:.0f} s ago  firm {m.firm[v[q], u[q]]:.0f}  tall {bool(D.tall[v[q], u[q]])}  really there: {real(f[q], l[q])}")
for s in map(int, sys.argv[1:]): look(s)
