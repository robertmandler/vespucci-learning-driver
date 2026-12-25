"""The score to beat: our hand-written driver (Basic_Driver_1) on courses neither driver has seen. py -B baseline.py <first> <last>"""
import sys, json, os, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent/"Basic_Driver_1"))
from test_courses import many, tell
if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2]); t = time.time()
    J = [(s, 1, "layout 5", [0, 4, 6, 8][s % 4], [.1, .25, .4][s % 3], 2.2) for s in range(a, b)]
    R = many(J, 4); tell("hand-written driver", R)
    json.dump(R, open(HERE/f"results/hand_{a}_{b}.json", "w"), indent=0, default=float); print("took", round(time.time()-t))
