"""room-reconstruction/seg_indoor_stage.py with SAM 3 made small enough for a 6 GB GPU. Same arguments.

The layers autocast runs in fp16 anyway are stored in fp16, and the photo is read once instead of once per search word;
the image encoder then leaves the GPU. The shared stage script itself is not changed.
"""
import os, runpy, sys
from pathlib import Path

import torch
from transformers import Sam3Model

_load, _forward = Sam3Model.from_pretrained, Sam3Model.forward
HALF = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)


# --desk photos: only a desk top is in view. It becomes the ground, and small things get their own search words.
DESK = {"keyboard": "keyboard", "computer mouse": "mouse", "calculator": "calculator", "notebook": "book",
        "envelope": "envelope", "wristwatch": "watch", "phone stand": "phone stand", "earbuds case": "earbuds case",
        "wallet": "wallet", "metal cup": "cup", "clothes": "soft"}


def load(*a, **k):
    if os.environ.get("ROOM_DESK") == "1":
        words = sys.modules["__main__"].SAM3_PROMPTS        # the stage script's own table, in memory only
        for w in [w for w, c in words.items() if c == "floor"]:
            del words[w]                                    # a floor seen past the desk is not the ground here
        for w in ("small object", "window"):                # not tried on desk close-ups
            words.pop(w, None)
        words.update(DESK, table="floor", desk="floor")
    m = _load(*a, **k)
    for x in m.modules():
        if isinstance(x, HALF):
            for p in x.parameters(recurse=False):
                p.data = p.data.half()
    return m


def forward(self, pixel_values=None, **k):
    if getattr(self, "_photo", None) is None:
        self._pixels, self._photo = pixel_values, self.get_vision_features(pixel_values=pixel_values)
        self.vision_encoder.to("cpu")
        torch.cuda.empty_cache()
        print("  photo read, the image encoder is off the GPU", flush=True)
    elif not torch.equal(self._pixels, pixel_values):       # a zoomed part; those come last, so the encoder can stay
        self.vision_encoder.to(pixel_values.device)
        self._pixels, self._photo = pixel_values, self.get_vision_features(pixel_values=pixel_values)
    return _forward(self, vision_embeds=self._photo, **k)


Sam3Model.from_pretrained, Sam3Model.forward = load, forward
stage = Path(__file__).resolve().parents[2] / "room-reconstruction" / "seg_indoor_stage.py"
sys.argv[0] = str(stage)
runpy.run_path(str(stage), run_name="__main__")
