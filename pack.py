"""Packs our two files into one line of text, to type into another computer. The line unpacks them and says whether they arrived whole."""
import base64, hashlib, lzma, json
F = ["practice_truck.py", "learn.py", "big_run.py"]; b = json.dumps({f: open(f, encoding="utf-8").read() for f in F}).encode(); s = base64.b64encode(lzma.compress(b, preset=9)).decode(); h = hashlib.sha256(b).hexdigest()[:12]
line = f"python3 -c \"import base64,lzma,json,hashlib;b=lzma.decompress(base64.b64decode('{s}'));print('whole' if hashlib.sha256(b).hexdigest()[:12]=='{h}' else 'BROKEN');[open(k,'w').write(v) for k,v in json.loads(b).items()]\""
open("results/type_this.txt", "w").write(line); print(len(line), "characters", h)
