"""Turns a driver that came back from another computer as text (on the clipboard) into a file again, and checks its fingerprint. py bring_home.py <new name>"""
import sys, re, base64, hashlib, subprocess; import numpy as np
s = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"], capture_output=True, text=True).stdout.replace("\r", ""); L = s.split("\n"); end = [i for i, l in enumerate(L) if l.startswith("END ")]
if not end: sys.exit(f"nothing to bring home: {len(s)} characters on the clipboard")
e = end[-1]; i = e
while i > 0 and re.fullmatch(r"[A-Za-z0-9+/=]+", L[i-1]): i -= 1
raw = base64.b64decode("".join(L[i:e])); _, n, h, note = L[e].split(" ", 3); good = len(raw) == int(n) and hashlib.sha256(raw).hexdigest() == h; print("fingerprint", "matches" if good else "DOES NOT MATCH", len(raw), note)
if not good: sys.exit(1)
f = np.frombuffer(raw, "f2").astype("f4"); out = {}; at = 0
for k, shape in zip(("p0", "p1", "p2", "p3", "p4", "p5", "ls"), ((88, 96), (96,), (96, 96), (96,), (96, 2), (2,), (2,))): m = int(np.prod(shape)); out[k] = f[at:at+m].reshape(shape); at += m
assert at == len(f); np.savez(sys.argv[1], **out, note=np.array(note)); print("saved", sys.argv[1])
