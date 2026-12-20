"""Print the text outputs of an executed notebook and (optionally) extract its figures:  python tools/dump_nb.py NB [--png DIR]"""
import base64
import json
import sys
from pathlib import Path

nb = json.load(open(sys.argv[1]))
png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
k = 0
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    print(f"--- cell {i} ---")
    for o in c["outputs"]:
        if o["output_type"] == "stream":
            print("".join(o["text"]).rstrip())
        elif o["output_type"] == "execute_result":
            print("".join(o["data"]["text/plain"]).rstrip())
        elif o["output_type"] == "display_data":
            k += 1
            print(f"[figure {k}]")
            if png:
                Path(png).mkdir(exist_ok=True)
                target = Path(png, f"{Path(sys.argv[1]).stem}_{k:02d}.png")
                target.write_bytes(base64.b64decode(o["data"]["image/png"]))
