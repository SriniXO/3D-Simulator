"""Split Meta's checkpoints into one ready-to-load file per part, storing linear/conv layers in fp16. Runs once, on the CPU.

usage: convert.py <raw folder> <parts folder> [part ...]
"""
import sys, time, gc, resource
from pathlib import Path
import lowmem  # noqa: F401
import dill
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from sam3d_objects.pipeline.inference_pipeline import InferencePipeline as P

raw, parts = Path(sys.argv[1]), Path(sys.argv[2])
parts.mkdir(parents=True, exist_ok=True)
cfg = OmegaConf.load(raw / "pipeline.yaml")
HALF = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.Conv3d)


_hub = torch.hub.load
# The DINO weights are inside SAM 3D's checkpoint (strict loading checks that), so don't download Meta's originals too.
torch.hub.load = lambda *a, **k: _hub(*a, **{**k, "pretrained": False})


def build(conf, ckpt, prefix, half):
    m = instantiate(conf)
    sd = torch.load(raw / ckpt, map_location="cpu", mmap=True, weights_only=False)
    if prefix:
        sd = {k[len(prefix):]: v for k, v in sd["state_dict"].items() if k.startswith(prefix)}
    want = {k: v.dtype for k, v in m.state_dict().items()}          # Meta builds some layers in fp16: keep that
    m.load_state_dict({k: v.to(want.get(k, v.dtype)) for k, v in sd.items()}, strict=True, assign=True)
    m.requires_grad_(False).eval()
    if half:
        for x in m.modules():
            if isinstance(x, HALF):
                for p in x.parameters(recurse=False):
                    p.data = p.data.half()
    # copy, so that the saved file holds only this part and not the mapped checkpoint
    for p in list(m.parameters()) + list(m.buffers()):
        p.data = p.data.clone()
    return m


ss, sl = OmegaConf.load(raw / "ss_generator.yaml")["module"], OmegaConf.load(raw / "slat_generator.yaml")["module"]
G, C = "_base_models.generator.", "_base_models.condition_embedder."


def mesh_dec():
    c = OmegaConf.load(raw / "slat_decoder_mesh.yaml"); c.device = "cuda"
    return build(c, "slat_decoder_mesh.ckpt", None, False)


def ss_gen():
    m = build(ss.generator.backbone, "ss_generator.ckpt", G, True)
    P.override_ss_generator_cfg_config(None, m, cfg_strength=cfg.get("ss_cfg_strength", 7), inference_steps=25,
                                       rescale_t=cfg.get("ss_rescale_t", 3), cfg_interval=[0, 500], cfg_strength_pm=0.0)
    return m


def slat_gen():
    m = build(sl.generator.backbone, "slat_generator.ckpt", G, True)
    P.override_slat_generator_cfg_config(None, m, cfg_strength=cfg.get("slat_cfg_strength", 5), inference_steps=25,
                                         rescale_t=cfg.get("slat_rescale_t", 3), cfg_interval=[0, 500])
    return m


def ss_dec():
    c = OmegaConf.load(raw / "ss_decoder.yaml"); c.pop("pretrained_ckpt_path", None)
    return build(c, "ss_decoder.ckpt", None, False)


jobs = {"ss_dec": ss_dec, "mesh_dec": mesh_dec, "slat_gen": slat_gen, "ss_gen": ss_gen,
        "slat_cond": lambda: build(sl.condition_embedder.backbone, "slat_generator.ckpt", C, True),
        "ss_cond": lambda: build(ss.condition_embedder.backbone, "ss_generator.ckpt", C, True)}
for name in sys.argv[3:] or jobs:
    if (parts / f"{name}.pt").exists():
        print(name, "already there"); continue
    t = time.time(); m = jobs[name]()
    for x in m.modules():
        if hasattr(x, "_random_generator"):
            x._random_generator = None       # PyTorch's global one; can't be loaded onto the GPU, lowmem.py puts it back
    n = sum(p.numel() for p in m.parameters())
    torch.save(m, parts / f"{name}.tmp", pickle_module=dill); (parts / f"{name}.tmp").rename(parts / f"{name}.pt")
    print(f"{name}: {n / 1e6:.0f}M params, {(parts / f'{name}.pt').stat().st_size / 2**30:.2f} GB, {time.time() - t:.0f}s, "
          f"peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB", flush=True)
    del m; gc.collect()
print("CONVERT_DONE")
