"""Look closer at each small thing SAM 3 found without a word for it: give it a name, or leave it out.

  name_things.py --image photo.png --found segmentation/

The same small vision model as in word_list.py sees each one in three crops, from close to wide. A name counts only when two
of the three agree and the closest one isn't "unknown", because the model guesses at tiny things. Handles, buttons and other parts of bigger things are left out,
unless SAM 3 was very sure. A thing without an agreed name stays a "small thing".
"""
import argparse, json, re, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from word_list import load

ASK = ("What is the object inside the red box? Answer with its common name in one to three words. If it is only a part of a bigger "
       "thing (a handle, button, screw, knob, leg, lever), name that part. If you can't tell, answer unknown.")
RAW, SURE = "small object", 0.8        # as in seg_indoor_stage.py
PARTS = set("""handle lever button knob screw bolt nail hook hinge lock keyhole latch leg wheel caster armrest switch socket outlet plug
cable cord wire tag label logo stain mark crack hole shadow reflection light wall floor tile window door corner edge""".split())
NO_NAME = set("unknown object item thing something nothing part none".split())
# names that room_twin.py knows as a small thing, with a better size and weight; other names keep the general ones
CLASS = {"book": "book", "notebook": "book", "magazine": "book", "bottle": "bottle", "cup": "cup", "mug": "cup", "glass": "glass",
         "plate": "plate", "tray": "tray", "clock": "clock", "ball": "ball", "vase": "vase", "scale": "scale", "towel": "soft",
         "cloth": "soft", "toy": "soft"}


def one(word):
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def decide(answers, score):
    """(keep, name) from the answers for one thing; the name is "" when they don't agree."""
    words = [one(re.sub(r"[^a-z -]", "", w.lower()).strip()) for w in answers]
    words = [re.sub(r"^(a|an|the) ", "", w) for w in words]
    last = [w.split()[-1] if w else "unknown" for w in words]
    if sum(w in PARTS for w in last) * 2 > len(last) and score < SURE:
        return False, ""
    word, n = Counter(last).most_common(1)[0]
    if n * 2 <= len(last) or word in NO_NAME | PARTS or last[0] in NO_NAME:
        return True, ""
    return True, min((w for w, l in zip(words, last) if l == word), key=len)


def crops(im, box, k):
    """The thing at box (0..1 of the photo) from close to wide, with a red frame around it."""
    x0, y0, x1, y1 = box[0] * im.width, box[1] * im.height, box[2] * im.width, box[3] * im.height
    for wide in (.6, 1.2, 2.0):
        e = max(x1 - x0, y1 - y0) * wide + 8 * k
        b = [int(v) for v in (max(0, x0 - e), max(0, y0 - e), min(im.width, x1 + e), min(im.height, y1 + e))]
        c = im.crop(b)
        z = 640 / max(c.size)
        c = c.resize((max(28, int(c.width * z)), max(28, int(c.height * z))), Image.LANCZOS)
        ImageDraw.Draw(c).rectangle([(x0 - 3 * k - b[0]) * z, (y0 - 3 * k - b[1]) * z, (x1 + 3 * k - b[0]) * z, (y1 + 3 * k - b[1]) * z],
                                    outline="red", width=3)
        yield c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--found", required=True)
    ap.add_argument("--no-ai", action="store_true", help="no names; keep only what SAM 3 was sure of")
    a = ap.parse_args()
    t0, found = time.time(), Path(a.found)
    seg = json.loads((found / "instances.json").read_text())
    z = np.load(found / "masks.npz")
    semantic, instance = z["semantic"], z["instance"].copy()
    H, W = instance.shape
    small = [o for o in seg["objects"] if o["raw_label"] == RAW]
    im = Image.open(a.image).convert("RGB")
    ask = load() if small and not a.no_ai else None
    for o in small:
        if ask:
            x0, y0, x1, y1 = o["bbox_xyxy"]
            answers = [ask(c, ASK, max_new_tokens=16) for c in crops(im, (x0 / W, y0 / H, (x1 + 1) / W, (y1 + 1) / H), im.width / W)]
            keep, name = decide(answers, o["score"])
        else:
            answers, keep, name = [], o["score"] >= SURE, ""
        print(f"{o['label']} ({o['score']:.2f}, {o['pixels']} px): {' | '.join(answers) or 'not looked at'} -> "
              f"{(name or 'no sure name') if keep else 'left out'}", flush=True)
        if not keep:
            instance[instance == o["id"]] = 0
            seg["objects"].remove(o)
        elif name:
            o["class"] = CLASS.get(name) or CLASS.get(name.split()[-1]) or o["class"]
            o["raw_label"], o["label"] = f"{name} (named close up)", ""
            o["name"] = name
    for o in small:                      # numbers that no other object has
        if o.get("name"):
            taken, n = {x["label"] for x in seg["objects"]}, 1
            while f"{o['name']} {n}" in taken:
                n += 1
            o["label"] = f"{o.pop('name')} {n}"
    np.savez_compressed(found / "masks.npz", semantic=semantic, instance=instance)
    (found / "instances.json").write_text(json.dumps(seg, indent=2))
    print(f"{len(small)} small things looked at in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
