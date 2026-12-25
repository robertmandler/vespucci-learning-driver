"""Puts a learned driver beside the hand-written one on the same courses. py compare.py <results file>"""
import json, sys
h = {r["seed"]: r for r in json.load(open("results/hand_2000_2024.json"))}; R = json.load(open(sys.argv[1])); ok = lambda r: r["laps"] >= 1 and not r["touched"]
for hill in (.1, .25, .4): S = [r for r in R if r["hills"] == hill]; print("hills", hill, " learned", sum(map(ok, S)), " hand", sum(ok(h[r["seed"]]) for r in S), " of", len(S), " closest to a thing", min(r["closest_in"] for r in S), "in")
b = [r for r in R if ok(r) and ok(h[r["seed"]])]; print("all: learned", sum(map(ok, R)), "hand", sum(ok(h[r["seed"]]) for r in R), "of", len(R), " touched", sum(r["touched"] > 0 for r in R)); print("both finished", len(b), " lap seconds: learned", round(sum(r["seconds"] for r in b)/max(1, len(b))), " hand", round(sum(h[r["seed"]]["seconds"] for r in b)/max(1, len(b))))
