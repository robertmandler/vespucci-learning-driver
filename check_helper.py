"""Checks the straighten-the-wheels helper in score.py. py -B check_helper.py <net.npz>
1. switched off, courses must come out exactly as recorded before it existed. 2. switched on, it must cut standing still. 3. a wrong one on purpose, turning the wheels FURTHER when refused, must not."""
import sys, json, score, run; from score import *
def go(seed, net, helped, wrong=False):
    class D(Learned):
        def __init__(s, line, cones=(), top=2.2, **k): super().__init__(line, cones, top=top, net=net, guard=True, helped=helped, **k)
        def step(s, *a, **k):
            out = super().step(*a, **k)
            if wrong: s.soft = min(2., s.soft+.2) if s.why.startswith("can not see") else max(1., s.soft-.04)
            assert wrong or 0 <= s.soft <= 1, "it may only straighten"
            return out
    run.Driver = D; T, d, L, R = run.course(seed, mount="layout 5", laps=1, rocks=[0, 4, 6, 8][seed % 4], hills=[.1, .25, .4][seed % 3], top=2.2, patience=12.); return R
if __name__ == "__main__":
    z = np.load(sys.argv[1]); net = [z[f"p{i}"].astype(float) for i in range(6)]; old = {r["seed"]: r for r in json.load(open(HERE/"results/v10_final_strict_3000_3024.json"))}; S = (3001, 3009, 3015, 3021); tot = {}
    for s in S:      # wrong runs with the real helper off, or the two cancel out and the check says nothing (it did, the first time)
        R = {k: go(s, net, *a) for k, a in dict(off=(False,), on=(True,), wrong=(False, True)).items()}
        same = R["off"]["said"] == old[s]["said"] and R["off"]["still_s"] == old[s]["still_s"]; print(s, "off: same as before" if same else "off: DIFFERENT", {k: (r["laps"], r["still_s"]) for k, r in R.items()}, flush=True)
        for k, r in R.items(): tot[k] = tot.get(k, 0)+r["still_s"]
    print("seconds still, all four:", {k: round(v, 1) for k, v in tot.items()}, "| ok" if tot["on"] < .6*tot["off"] and tot["wrong"] > .9*tot["off"] else "| BAD")
