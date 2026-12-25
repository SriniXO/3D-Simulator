"""Look at the photo and write down what is in it: extra search words for SAM 3.

  word_list.py --image photo.png --out words.json

A small vision model (Qwen3.5-2B, 4.4 GB on the GPU) sees six overlapping parts of the photo. Asked about the whole photo at
once it misses small things and sometimes goes on listing things that aren't there. It only suggests: a word counts when
SAM 3 then finds it in the photo. Words the finder already knows are left out.
"""
import argparse, json, re, sys, time
from pathlib import Path

from PIL import Image

MODEL = "Qwen/Qwen3.5-2B"
ASK = ("List every separate physical object you can see in this part of a photo of a room, also small, half hidden and cut "
       "off ones, and things lying on ledges, shelves and window sills. Use a short common noun phrase of one to three words "
       "for each, in English, singular, without counts. Don't list things that are only printed in a picture. Answer with "
       "one comma-separated line and nothing else.")
PER_PART, MOST = 12, 30
# parts of the room or of other things, people, and words that find scraps
SKIP = set("""wall floor tile ceiling window door frame doorway curtain rod corner room beam pillar outlet socket switch plug cable
cord wire hook paper sticker label note mark light shadow reflection person man woman child hand foot leg arm handle drawer
seat backrest armrest cover fabric wood object item thing print pattern photo background surface tablecloth""".split())
# other names for things the finder knows (a word it has no name for keeps its own name and gets a general size and weight)
SAME = {"couch": "sofa", "tv": "television", "monitor": "computer monitor", "backpack": "bag", "handbag": "bag", "plant": "potted plant",
        "bin": "trash can", "dustbin": "trash can", "fridge": "refrigerator", "bookshelf": "bookcase", "carpet": "rug", "mat": "rug",
        "tumbler": "cup", "pot": "vase", "cupboard": "cabinet", "closet": "wardrobe", "blanket": "cloth", "sill": "window sill",
        "ledge": "window sill", "calendar": "wall calendar", "box": "cardboard box", "carton": "cardboard box"}
CLASS = {"towel": "soft", "bedsheet": "soft", "jacket": "soft", "shirt": "soft", "clothes": "soft", "glass": "glass", "bowl": "plate",
         "plate": "plate", "tray": "tray", "jar": "bottle", "jug": "vase", "bucket": "bin", "suitcase": "box", "ottoman": "ottoman",
         "picture frame": "picture", "painting": "picture", "poster": "picture", "picture": "picture", "mirror": "picture", "rack": "shelf"}


def tidy(answers, known):
    """{search word: class} from the model's lines."""
    out = {}
    for line in answers:
        for w in [re.sub(r"[^a-z -]", "", w.lower()).strip() for w in line.split(",")][:PER_PART]:
            w = re.sub(r"^(a|an|the|some) ", "", w)
            last = w.split()[-1] if w else ""
            if not w or len(w.split()) > 3 or {last, last.rstrip("s")} & SKIP or w in SKIP:
                continue
            if any(x in known or SAME.get(x) in known for x in (w, last, last.rstrip("s"))):
                continue
            if w.rstrip("s") in out or w + "s" in out:
                continue
            out.setdefault(w, CLASS.get(w) or CLASS.get(last) or w)
    return dict(list(out.items())[:MOST])


def parts(im):
    W, H = im.size
    for r in range(2):
        for c in range(3):
            x = im.crop((int(c * W * .3), int(r * H * .4), int(c * W * .3 + W * .4), int(r * H * .4 + H * .6)))
            s = min(1280 / x.width, 960 / x.height)
            yield x.resize((int(x.width * s), int(x.height * s)), Image.LANCZOS)


def load():
    """The model, as a function: ask(picture, question) -> answer."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()

    def ask(x, question, **how):
        msg = [{"role": "user", "content": [{"type": "image", "image": x}, {"type": "text", "text": question}]}]
        i = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                                     enable_thinking=False).to("cuda")
        with torch.no_grad():
            o = model.generate(**i, do_sample=False, **how)
        return proc.decode(o[0, i["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return ask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = (Path(__file__).resolve().parents[2] / "room-reconstruction" / "seg_indoor_stage.py").read_text(encoding="utf-8")
    space = {}
    exec(re.search(r"^SAM3_PROMPTS = \{.*?^\}", src, re.M | re.S).group(0), space)
    t0 = time.time()
    ask = load()
    answers = []
    for x in parts(Image.open(a.image).convert("RGB")):
        answers.append(ask(x, ASK, max_new_tokens=100, repetition_penalty=1.05))
        print("saw:", answers[-1], flush=True)
    words = tidy(answers, space["SAM3_PROMPTS"])
    Path(a.out).write_text(json.dumps(words, indent=1))
    print("extra words:", ", ".join(words) or "none")
    import torch
    print(f"done in {time.time() - t0:.0f}s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
