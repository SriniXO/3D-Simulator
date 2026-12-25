"""Stage 2: indoor segmentation, runs in the 'seg' env.

Writes masks.npz (semantic: 0 none, 1 floor, 2 wall, 3 ceiling; instance: 0 none, k = object k),
instances.json and segmentation_overlay.png.

Backends: SAM 3 (text prompts, gated on Hugging Face, needs HF_TOKEN) or
Mask2Former ADE20K panoptic (open, 150 indoor + outdoor classes).
"""
import argparse, json, os, re, time, traceback
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

SEM = {"floor": 1, "wall": 2, "ceiling": 3}
# Big furniture is often scored low (a plain white wardrobe looks like wall) and then lost to the
# "wall" segment. Such classes get a second chance at a lower score if their mask is large.
BIG_FURNITURE = {"wardrobe", "cabinet", "shelf", "refrigerator"}
PRINTED = {"calendar", "picture"}      # flat things with pictures on them
ANY_SMALL, ANY_SMALL_SCORE = "small object", 0.8      # finds small things nobody has a word for; the named finds go first
ZOOM_SCORE = 0.6                        # for --zoom, where every small find is looked at once more afterwards
EXTRA_SCORE = 0.6                       # for --words: nobody checked those words, so SAM 3 must be surer
WINDOW_SCORE = 0.5
# Where many things stand together. --zoom looks closer at these places instead of at the whole photo.
HOLDERS = {"table", "counter", "shelf", "cabinet", "wardrobe", "ledge"}
MOST_PLACES, CROWDED = 4, 6              # so many finds in one place: look once more, at its two halves
SEATS = {"sofa", "chair", "armchair", "bench", "bed"}

# SAM 3 text prompt -> canonical class (the class names room_twin.py knows).
SAM3_PROMPTS = {
    "floor": "floor", "rug": "floor", "carpet": "floor",
    "wall": "wall", "door": "wall", "window": "wall",
    "ceiling": "ceiling",
    "table": "table", "desk": "table", "coffee table": "table", "kitchen counter": "counter",
    "cabinet": "cabinet", "chest of drawers": "cabinet", "wardrobe": "wardrobe", "shelf": "shelf",
    "bookcase": "shelf", "sofa": "sofa", "bed": "bed", "refrigerator": "refrigerator",
    "chair": "chair", "armchair": "armchair", "stool": "stool", "bench": "bench",
    "cardboard box": "box", "plastic storage bin": "bin", "basket": "basket", "bag": "bag",
    "trash can": "trash can", "bottle": "bottle", "cup": "cup", "mug": "cup", "vase": "vase",
    "book": "book", "lamp": "lamp", "potted plant": "plant", "laptop": "laptop",
    "computer monitor": "monitor", "television": "monitor", "pillow": "soft", "cushion": "soft",
    "clock": "clock", "fan": "fan", "ball": "ball", "microwave": "microwave", "toy": "soft", "cloth": "soft",
    "window sill": "ledge", "rolled paper": "roll", "wall calendar": "calendar",
    "small object": "small thing",
}

# ADE20K label (first name before ',' or ';', lower-case) -> canonical class.
ADE_MAP = {
    "floor": "floor", "rug": "floor", "carpet": "floor",
    "wall": "wall", "windowpane": "wall", "window": "wall", "door": "wall", "double door": "wall",
    "screen door": "wall", "painting": "wall", "picture": "wall", "poster": "wall", "bulletin board": "wall",
    "ceiling": "ceiling",
    "table": "table", "desk": "table", "coffee table": "table", "pool table": "table",
    "counter": "counter", "countertop": "counter", "kitchen island": "counter", "buffet": "cabinet",
    "cabinet": "cabinet", "chest of drawers": "cabinet", "chest": "cabinet", "case": "cabinet",
    "wardrobe": "wardrobe", "closet": "wardrobe", "press": "wardrobe",
    "shelf": "shelf", "bookcase": "shelf", "sofa": "sofa", "couch": "sofa", "bed": "bed",
    "refrigerator": "refrigerator", "icebox": "refrigerator",
    "stove": "appliance", "oven": "appliance", "dishwasher": "appliance", "washer": "appliance",
    "bathtub": "bathtub", "sink": "fixture", "toilet": "fixture", "fireplace": "fixture", "radiator": "fixture",
    "chair": "chair", "swivel chair": "chair", "seat": "chair", "armchair": "armchair", "stool": "stool",
    "bench": "bench", "ottoman": "ottoman", "pouf": "ottoman",
    "box": "box", "basket": "basket", "bag": "bag", "ashcan": "trash can", "trash can": "trash can",
    "bottle": "bottle", "vase": "vase", "glass": "glass", "plate": "plate", "tray": "tray",
    "book": "book", "lamp": "lamp", "plant": "plant", "flower": "plant", "pot": "plant", "flowerpot": "plant",
    "computer": "computer", "monitor": "monitor", "crt screen": "monitor", "television receiver": "monitor",
    "television": "monitor", "cushion": "soft", "pillow": "soft", "blanket": "soft", "towel": "soft",
    "apparel": "soft", "plaything": "soft", "toy": "soft", "clock": "clock", "fan": "fan", "ball": "ball",
    "microwave": "microwave", "barrel": "barrel",
}

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--backend", default="auto", choices=["auto", "sam3", "mask2former"])
ap.add_argument("--score", type=float, default=0.4)
ap.add_argument("--rescue-score", type=float, default=0.15,
                help="lower score accepted for BIG furniture (wardrobe, cabinet, shelf, fridge) covering a large "
                     "area; 0 turns the rescue off")
ap.add_argument("--rescue-min-area", type=float, default=0.015, help="fraction of the photo a rescued mask must cover")
ap.add_argument("--fp16", type=int, default=1, help="1 = half precision on the GPU (less memory)")
ap.add_argument("--m2f-model", default="facebook/mask2former-swin-large-ade-panoptic")
ap.add_argument("--words", default="", help="JSON file with extra search words for SAM 3: {word: class}")
ap.add_argument("--zoom", default="", help="the same photo, as large as there is: look closer at tables, shelves, cupboards and the like for small things. "
                                           "Finds more, also handles and buttons, so only for use with something that checks the finds")
a = ap.parse_args()

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_fp16 = bool(a.fp16) and dev == "cuda"
image = Image.open(a.image).convert("RGB")
W, H = image.size
rgb = np.asarray(image)
t0 = time.time()


def autocast():
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16)


def to_float(outputs):
    """Post-process in float32 (half-precision logits can misbehave in sigmoid / softmax)."""
    for k, v in list(outputs.items()):
        if torch.is_tensor(v) and v.is_floating_point():
            outputs[k] = v.float()
    return outputs


def run_sam3():
    from transformers import Sam3Model, Sam3Processor
    model = Sam3Model.from_pretrained("facebook/sam3").to(dev).eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    found = []
    extra = json.loads(Path(a.words).read_text()) if a.words else {}
    extra = {w: c for w, c in extra.items() if w not in SAM3_PROMPTS}
    for prompt, cls in {**SAM3_PROMPTS, **extra}.items():
        rescue = cls in BIG_FURNITURE and 0 < a.rescue_score < a.score
        inputs = proc(images=image, text=prompt, return_tensors="pt").to(dev)
        with torch.no_grad(), autocast():
            outputs = to_float(model(**inputs))
        res = proc.post_process_instance_segmentation(
            outputs, threshold=a.rescue_score if rescue else a.score, mask_threshold=0.5,
            target_sizes=inputs.get("original_sizes").tolist())[0]
        for m, s in zip(res["masks"], res["scores"]):
            m = np.asarray(m.cpu() if torch.is_tensor(m) else m).astype(bool)
            if prompt in extra and float(s) < EXTRA_SCORE:
                continue
            if prompt == ANY_SMALL and (float(s) < (ZOOM_SCORE if a.zoom else ANY_SMALL_SCORE) or m.mean() > 0.02):
                continue
            low = float(s) < a.score
            if low and m.mean() < a.rescue_min_area:
                continue                 # low-score big-furniture masks only count when they are large
            found.append({"class": cls, "raw": prompt + (" (low-score rescue)" if low else ""),
                          "score": float(s), "mask": m, "rescued": low})
        if len(res["masks"]):
            print(f"  '{prompt}': {len(res['masks'])}")
    if a.zoom and ANY_SMALL in SAM3_PROMPTS:
        found = [f for f in found if f["raw"] != ANY_SMALL] + zoom(
            model, proc, [f for f in found if f["raw"] == ANY_SMALL], places(found, W, H), extra)
    return found


def places(found, W, H):
    """Boxes (x0, y0, x1, y1) around the tables, shelves, cupboards and the like, with what stands on them; at most MOST_PLACES,
    those with the most things first."""
    things = [f for f in found if f["class"] not in HOLDERS | SEATS and f["class"] not in SEM and f["mask"].any()]
    boxes = []
    for f in sorted((f for f in found if f["class"] in HOLDERS), key=lambda f: -f["mask"].sum()):
        rows = f["mask"].sum(1)
        ys, xs = np.nonzero(rows)[0], np.nonzero(f["mask"].any(0))[0]
        if not len(ys) or len(xs) < 0.05 * W:
            continue
        x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
        if f["class"] in ("table", "counter"):           # only the top, not the legs
            y1 = np.nonzero(rows >= 0.5 * rows.max())[0][-1] + 1
        top, n = y0, 0
        for t in things:
            ty, tx = np.nonzero(t["mask"].any(1))[0], np.nonzero(t["mask"].any(0))[0]
            if x0 <= tx.mean() <= x1 and y0 - 0.01 * H <= ty[-1] <= y1 + 0.02 * H and len(tx) < 1.2 * (x1 - x0):
                top, n = min(top, ty[0]), n + 1
        side, up = 0.06 * (x1 - x0), 0.15 * min(x1 - x0, 0.5 * W)
        b = (int(max(0, x0 - side)), int(max(0, top - up)), int(min(W, x1 + side)), int(min(H, y1 + 0.03 * H)))
        area = lambda q: max(0, q[2] - q[0]) * max(0, q[3] - q[1])
        both = lambda q: area((max(b[0], q[0]), max(b[1], q[1]), min(b[2], q[2]), min(b[3], q[3])))
        if not any(both(q) > 0.7 * min(area(b), area(q)) for _, q in boxes):       # "table" and "desk" are the same one
            boxes.append((n, b))
    return [b for _, b in sorted(boxes, key=lambda q: -q[0])[:MOST_PLACES]]


def halves(b):
    """A place in two overlapping halves, along its longer side."""
    x0, y0, x1, y1 = b
    w, h = int(0.58 * (x1 - x0)), int(0.58 * (y1 - y0))
    return [(x0, y0, x0 + w, y1), (x1 - w, y0, x1, y1)] if x1 - x0 >= y1 - y0 else [(x0, y0, x1, y0 + h), (x0, y1 - h, x1, y1)]


def zoom(model, proc, small, where, words):
    """Things found while looking closer at the places in `where`, together with the small ones already found in the whole photo.
    words: {search word: class} that may be there as well. No table or shelf in the photo: six overlapping parts of it."""
    big = Image.open(a.zoom).convert("RGB")
    k, q, named = big.width / W, big.height / H, []

    def look(b, prompts):
        x0, y0, x1, y1 = b
        part, n = big.crop((int(x0 * k), int(y0 * q), int(x1 * k), int(y1 * q))), 0
        for prompt, cls in prompts.items():
            inputs = proc(images=part, text=prompt, return_tensors="pt").to(dev)
            with torch.no_grad(), autocast():
                outputs = to_float(model(**inputs))
            res = proc.post_process_instance_segmentation(outputs, threshold=ZOOM_SCORE, mask_threshold=0.5,
                                                          target_sizes=[(y1 - y0, x1 - x0)])[0]
            for m, s in zip(res["masks"], res["scores"]):
                m = np.asarray(m.cpu() if torch.is_tensor(m) else m).astype(bool)
                cut = (x0 > 0 and m[:, :2].any()) or (x1 < W and m[:, -2:].any()) or (y0 > 0 and m[:2].any()) or (y1 < H and m[-2:].any())
                if cut or not m.any() or m.sum() > 0.02 * W * H:       # cut off here, so another look has it whole
                    continue
                full = np.zeros((H, W), bool)
                full[y0:y1, x0:x1] = m
                (small if prompt == ANY_SMALL else named).append({"class": cls, "raw": prompt, "score": float(s), "mask": full, "rescued": False})
                n += prompt == ANY_SMALL
        return n

    any_small = {ANY_SMALL: SAM3_PROMPTS[ANY_SMALL]}
    for b in where:
        n = look(b, {**any_small, **words})
        print(f"  looked closer at {b}: {n} small things")
        if n >= CROWDED:
            for h in halves(b):
                look(h, any_small)
    if not where:
        for r in range(2):
            for c in range(3):
                look(tuple(int(v) for v in (c * W * .3, r * H * .4, c * W * .3 + W * .4, r * H * .4 + H * .6)), any_small)
    best = []
    for f in sorted(small, key=lambda f: -f["score"]):
        if not any((f["mask"] & b["mask"]).sum() > 0.4 * min(f["mask"].sum(), b["mask"].sum()) for b in best):
            best.append(f)
    print(f"  '{ANY_SMALL}' with zoom: {len(best)}, and {len(named)} by name")
    return named + best


def ade_name(label):
    return re.split(r"[,;]", label)[0].strip().lower()


def run_mask2former():
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    proc = AutoImageProcessor.from_pretrained(a.m2f_model)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(a.m2f_model).to(dev).eval()
    inputs = proc(images=image, return_tensors="pt").to(dev)
    with torch.no_grad(), autocast():
        outputs = to_float(model(**inputs))
    res = proc.post_process_panoptic_segmentation(outputs, threshold=a.score, target_sizes=[(H, W)])[0]
    seg = res["segmentation"].cpu().numpy()
    found, skipped = [], {}
    for info in res["segments_info"]:
        raw = model.config.id2label[info["label_id"]]
        cls = ADE_MAP.get(ade_name(raw))
        if cls is None:
            skipped[ade_name(raw)] = skipped.get(ade_name(raw), 0) + 1
            continue
        found.append({"class": cls, "raw": raw, "score": float(info.get("score", 1.0)), "mask": seg == info["id"]})
    if skipped:
        print("  ignored ADE classes (not in the room class table):", skipped)
    if 0 < a.rescue_score < a.score:
        found += rescue_big_furniture(outputs, model.config.id2label)
    return found


def rescue_big_furniture(outputs, id2label):
    """Second look at the queries panoptic post-processing threw away: keep big-furniture ones that
    have at least rescue_score probability for a big-furniture class and a large mask.

    The panoptic step keeps a query only if its TOP class scores >= --score. A white wardrobe can come out
    as 'wall 0.5 / wardrobe 0.3' and vanish. Here the wardrobe probability alone is checked.
    Pixels already given to an object are not taken (the de-duplication below handles that)."""
    big_ids = [i for i, n in id2label.items() if ADE_MAP.get(ade_name(n)) in BIG_FURNITURE]
    if not big_ids:
        return []
    probs = torch.softmax(outputs["class_queries_logits"][0].float(), dim=-1)[:, :-1]    # drop "no object"
    big_p, big_k = probs[:, big_ids].max(dim=-1)
    # same mask resizing as the panoptic post-processing (384 x 384, then the photo size)
    ml = outputs["masks_queries_logits"][0].float()[None]
    ml = torch.nn.functional.interpolate(ml, size=(384, 384), mode="bilinear", align_corners=False)
    out = []
    for q in torch.nonzero(big_p >= a.rescue_score).flatten().tolist():
        lab = big_ids[int(big_k[q])]
        mq = torch.nn.functional.interpolate(ml[:, q:q + 1], size=(H, W), mode="bilinear", align_corners=False)
        m = (mq[0, 0].sigmoid() > 0.5).cpu().numpy()
        if m.mean() < a.rescue_min_area:
            continue
        if int(probs[q].argmax()) == lab and float(probs[q].max()) >= a.score:
            continue                     # the panoptic pass already kept this query
        if m.any(axis=0).mean() > 0.6:
            continue                     # spans most of the photo width: a wall, not furniture
        name = ade_name(id2label[lab])
        p = float(big_p[q])
        print(f"  rescued low-score {name}: p={p:.2f}, {100 * m.mean():.1f}% of the photo")
        out.append({"class": ADE_MAP[name], "raw": f"{name} (low-score rescue)", "score": p, "mask": m,
                    "rescued": True})
    return out


backend = a.backend
if backend == "auto":
    backend = "sam3" if os.environ.get("HF_TOKEN") else "mask2former"
try:
    print("Segmentation backend:", backend, "| fp16:", use_fp16)
    found = run_sam3() if backend == "sam3" else run_mask2former()
except Exception:
    if backend != "sam3":
        raise
    traceback.print_exc()
    print("\nSAM 3 failed (no access to facebook/sam3 yet?). Falling back to Mask2Former.")
    backend = "mask2former"
    found = run_mask2former()

# Semantic map for floor / wall / ceiling; instance map for everything else.
semantic = np.zeros((H, W), np.uint8)
for f in sorted((f for f in found if f["class"] in SEM), key=lambda f: f["score"]):
    semantic[f["mask"]] = SEM[f["class"]]

# Objects: biggest first, and drop near-duplicates (SAM 3 finds the same table for "table" and "desk").
instance = np.zeros((H, W), np.int32)
objects = []
min_px = max(80, int(0.0002 * W * H))
cands = sorted((f for f in found if f["class"] not in SEM), key=lambda f: (f["raw"] == ANY_SMALL, -f["score"], -f["mask"].sum()))
# A seat's own cushions lie inside the seat's mask (a loose one is left out of it). They are part of the seat: counted
# on their own they would cover most of it, and a seat half hidden behind another chair would be dropped below.
seats = [f["mask"] for f in cands if f["class"] in SEATS]
cands = [f for f in cands if f["raw"] not in ("cushion", "pillow")
         or not any((f["mask"] & s).sum() >= 0.9 * f["mask"].sum() for s in seats)]
# A plant printed on a calendar is not a plant.
flat = [f["mask"] for f in cands if f["class"] in PRINTED]
cands = [f for f in cands if f["class"] in PRINTED
         or not any((f["mask"] & p).sum() >= 0.9 * f["mask"].sum() for p in flat)]
for f in cands:
    m = f["mask"]
    if m.sum() < min_px * (5 if f["raw"] == "cloth" else 1):      # "cloth" also finds scraps
        continue
    # a bigger mask that swallows an object we already have (the whole wardrobe vs. its upper doors):
    # same thing, so grow that object instead of adding a second one
    same = None
    for o in objects:
        if o["class"] == f["class"] or {o["class"], f["class"]} <= BIG_FURNITURE:
            om = instance == o["id"]
            if (om & m).sum() >= 0.8 * om.sum():
                same = o
                break
    if same is not None:
        grow = m & (instance == 0)
        instance[grow] = same["id"]
        ys, xs = np.nonzero(instance == same["id"])
        same.update(pixels=int(len(xs)), bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
        same["merged"] = same.get("merged", 0) + 1
        continue
    free = m & (instance == 0)
    if free.sum() < 0.5 * m.sum():       # mostly covered by an object we already have
        continue
    oid = len(objects) + 1
    instance[free] = oid
    ys, xs = np.nonzero(free)
    n_same = sum(o["class"] == f["class"] for o in objects) + 1
    objects.append({"id": oid, "class": f["class"], "label": f"{f['class']} {n_same}", "raw_label": f["raw"],
                    "score": round(f["score"], 3), "pixels": int(free.sum()), "rescued": bool(f.get("rescued")),
                    "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
semantic[instance > 0] = 0

# Windows count as wall above. They are also noted on their own, after everything that stands in front of them,
# so that the room can show them on the wall.
panes = []
for f in sorted((f for f in found if f["raw"] == "window" and f["score"] >= WINDOW_SCORE), key=lambda f: -f["mask"].sum()):
    if f["mask"].mean() >= 0.005 and not any((f["mask"] & p).sum() > 0.5 * f["mask"].sum() for p in panes):
        panes.append(f["mask"])
        free = f["mask"] & (instance == 0) & (semantic == SEM["wall"])
        if free.sum() < 0.3 * f["mask"].sum():
            continue
        oid = max([o["id"] for o in objects], default=0) + 1
        instance[free] = oid
        ys, xs = np.nonzero(free)
        objects.append({"id": oid, "class": "window", "label": f"window {sum(o['class'] == 'window' for o in objects) + 1}",
                        "raw_label": "window", "score": round(f["score"], 3), "pixels": int(free.sum()), "rescued": False,
                        "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
print(f"{len(objects)} objects:", sorted({o['class'] for o in objects}))
print("floor / wall / ceiling cover " + " / ".join(f"{100 * (semantic == v).mean():.0f}%" for v in (1, 2, 3)) + " of the photo")

np.savez_compressed(out / "masks.npz", semantic=semantic, instance=instance)
peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0
(out / "instances.json").write_text(json.dumps({"backend": backend, "semantic_ids": SEM, "objects": objects,
                                                 "gpu_peak_gb": round(peak, 2)}, indent=2))

# Overlay preview.
rng = np.random.default_rng(0)
over = rgb.astype(np.float32).copy()
for v, c in ((1, (60, 200, 60)), (2, (70, 110, 230)), (3, (230, 200, 60))):
    over[semantic == v] = 0.55 * over[semantic == v] + 0.45 * np.array(c)
for o in objects:
    m = instance == o["id"]
    over[m] = 0.4 * over[m] + 0.6 * rng.integers(40, 255, 3)
over = over.astype(np.uint8)
for o in objects:
    x0, y0, x1, y1 = o["bbox_xyxy"]
    cv2.rectangle(over, (x0, y0), (x1, y1), (255, 255, 255), 1)
    cv2.putText(over, f"{o['id']}:{o['class']}", (x0 + 2, max(12, y0 + 12)), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)
Image.fromarray(over).save(out / "segmentation_overlay.png")
print(f"done in {time.time() - t0:.0f}s, GPU peak {peak:.2f} GB")
