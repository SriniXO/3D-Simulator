# Run: python local-gpu/tests/test_name_things.py   (no GPU, no model; needs NumPy and Pillow)
"""Names for small things: only agreed ones count, and parts of furniture are left out."""
import json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from name_things import crops, decide


def main():
    checks = [("an agreed name counts", decide(["remote control", "a remote", "Remote control."], .7) == (True, "remote control")),
              ("a single guess doesn't", decide(["unknown", "mouse", "brick"], .9) == (True, "")),
              ("no name when it can't be told from close by", decide(["unknown", "mouse", "mouse"], .9) == (True, "")),
              ("unknown is not a name", decide(["unknown", "unknown", "unknown"], .65) == (True, "")),
              ("a handle is left out", not decide(["handle", "door handle", "lever"], .6)[0]),
              ("a very sure find stays, without the name of a part", decide(["button", "button", "remote"], .9) == (True, "")),
              ("one and many are the same", decide(["books", "book", "paper"], .7) == (True, "book"))]
    im = Image.new("RGB", (400, 300), "white")
    checks.append(("a thing in the corner of the photo works", len(list(crops(im, (0, 0, .02, .02), 1))) == 3))
    with tempfile.TemporaryDirectory() as d:
        inst = np.zeros((300, 400), np.int32)
        inst[10:20, 10:20], inst[50:60, 50:60], inst[90:99, 90:99] = 1, 2, 3
        obj = [{"id": i, "class": "small thing", "label": f"small thing {i}", "raw_label": raw, "score": s, "pixels": 100, "bbox_xyxy": [0, 0, 9, 9]}
               for i, raw, s in ((1, "small object", .9), (2, "small object", .7), (3, "cup", .5))]
        np.savez_compressed(Path(d, "masks.npz"), semantic=np.zeros((300, 400), np.uint8), instance=inst)
        Path(d, "instances.json").write_text(json.dumps({"backend": "x", "objects": obj}))
        im.save(Path(d, "p.png"))
        subprocess.run([sys.executable, str(SCRIPTS / "name_things.py"), "--image", str(Path(d, "p.png")), "--found", d, "--no-ai"], check=True,
                       stdout=subprocess.DEVNULL)
        left = [o["id"] for o in json.loads(Path(d, "instances.json").read_text())["objects"]]
        with np.load(Path(d, "masks.npz")) as z:
            ids = sorted(np.unique(z["instance"]).tolist())
        checks.append(("without the AI only sure finds stay, and named ones are not touched", left == [1, 3] and ids == [0, 1, 3]))
    for name, ok in checks:
        print("PASS" if ok else "FAIL", name)
    return all(ok for _n, ok in checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
