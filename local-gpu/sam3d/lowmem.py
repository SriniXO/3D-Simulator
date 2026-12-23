"""SAM 3D Objects in under 6 GB of GPU memory.

Nothing about the maths changes, only what sits on the GPU and when:
* each part (image encoder, shape model, detail model, mesh decoder) is loaded, used and freed on its own;
* the layers autocast would run in fp16 anyway are stored in fp16, so half the size with the same result;
* Meta's dense attention mask is replaced (as in the Kaggle notebook);
* the surface is extracted only where there is an object, not on the full 256^3 grid;
* if a crumpled thing such as a bag still doesn't fit, its last step runs again with the big parts in normal memory.
"""
import gc, importlib, os, resource, time, types
from pathlib import Path

os.environ.setdefault("LIDRA_SKIP_INIT", "true")
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import dill
import numpy as np
import torch
from omegaconf import OmegaConf
from hydra.utils import instantiate
import sam3d_objects  # noqa: F401
from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap
from sam3d_objects.model.backbone.tdfy_dit.models.structured_latent_vae.base import SparseTransformerBase
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse import SparseTensor
from sam3d_objects.model.backbone.tdfy_dit.representations.mesh import cube2mesh as c2m
from sam3d_objects.model.backbone.tdfy_dit.representations.mesh.utils_cube import cube_corners, sparse_cube2verts

STEPS = 25


# ---------------------------------------------------------------- attention without the N x N mask
def lean_masked_sdpa(q, k, v, q_seqlen, kv_seqlen):
    sdpa = torch.nn.functional.scaled_dot_product_attention
    if len(q_seqlen) == 1:
        return sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)[0]
    ql, kl = torch.as_tensor(q_seqlen, device=q.device), torch.as_tensor(kv_seqlen, device=q.device)
    q_ok = torch.arange(int(ql.max()), device=q.device)[None] < ql[:, None]
    k_ok = torch.arange(int(kl.max()), device=q.device)[None] < kl[:, None]

    def pad(x, ok):
        y = x.new_zeros(*ok.shape, *x.shape[2:])
        y[ok] = x[0]
        return y.transpose(1, 2)

    out = sdpa(pad(q, q_ok), pad(k, k_ok), pad(v, k_ok), attn_mask=k_ok[:, None, None, :])
    return out.transpose(1, 2)[q_ok]


for _n in ("full_attn", "windowed_attn", "serialized_attn"):
    _m = importlib.import_module(f"sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.{_n}")
    if hasattr(_m, "masked_sdpa"):
        _m.masked_sdpa = lean_masked_sdpa


# ---------------------------------------------------------------- surface extraction on occupied cells only
def _lookup(sorted_ids, ids):
    """Index of each id in sorted_ids, and whether it is there."""
    i = torch.searchsorted(sorted_ids, ids).clamp(max=len(sorted_ids) - 1)
    return i, sorted_ids[i] == ids


def _case_id_sparse(self, occ_fx8, surf_cubes, res):
    """FlexiCubes' _get_case_id, looking neighbours up by id instead of in a dense res^3 table."""
    ids = self._cube_ids                      # sorted linear ids; every cube given is a surface cube
    case_ids = (occ_fx8 * self.cube_corners_idx.to(ids.device).unsqueeze(0)).sum(-1)
    cfg = self.check_table.to(ids.device)[case_ids]
    chk = torch.nonzero(cfg[:, 0] == 1)[:, 0]
    if len(chk) == 0:
        return case_ids
    pc, pid = cfg[chk], ids[chk]
    adj = torch.stack([pid // res**2, pid // res % res, pid % res], 1) + pc[:, 1:4]
    ok = ((adj >= 0) & (adj < res)).all(1)
    i, hit = _lookup(pid, (adj[:, 0] * res + adj[:, 1]) * res + adj[:, 2])
    inv = ok & hit
    case_ids[chk[inv]] = pc[inv][:, -1]
    return case_ids


def _unique_pairs(x, dim=None, **kw):
    """torch.unique for the CPU. Pairs of numbers are packed into one number each: same order, but seconds, not minutes."""
    if dim != 0 or x.ndim != 2 or x.shape[1] != 2:
        return _torch_unique(x, dim=dim, **kw)
    n = int(x.max()) + 1
    out = _torch_unique(x[:, 0].long() * n + x[:, 1], **kw)
    ids, *rest = out if isinstance(out, tuple) else (out,)
    pairs = torch.stack([ids // n, ids % n], 1)
    return (pairs, *rest) if rest else pairs


_torch_unique = torch.unique


def _mean_at_corners(coords, sdf, deform, color, rv):
    """sparse_cube2verts for the CPU: sorts one number per corner instead of rows, and adds up one corner at a time."""
    corners = cube_corners.to(coords)
    ids = ((coords[:, None, 0] + corners[None, :, 0]) * rv + coords[:, None, 1] + corners[None, :, 1]) * rv \
        + coords[:, None, 2] + corners[None, :, 2]
    vid, at = torch.unique(ids, return_inverse=True)
    del ids
    total, n = torch.zeros(len(vid), 4 + color.shape[-1]), torch.zeros(len(vid), 1)
    for c in range(8):
        total.index_add_(0, at[:, c], torch.cat([sdf[:, c], deform[:, c], color[:, c]], -1).float())
        n.index_add_(0, at[:, c], torch.ones(len(at), 1))
    return torch.stack([vid // rv**2, vid // rv % rv, vid % rv], 1), total.div_(n)


def sparse_extract(self, cubefeats, training=False):
    """Same mesh as SparseFeatures2Mesh.__call__, without its dense 256^3 grids (about 4 GB)."""
    res, rv = self.res, self.res + 1
    coords, feats = cubefeats.coords[:, 1:].long(), cubefeats.feats
    sdf, deform, color, weights = [self.get_layout(feats, n) for n in ("sdf", "deform", "color", "weights")]
    if feats.is_cuda:
        v_pos, v_attrs, _ = sparse_cube2verts(coords, torch.cat([sdf + self.sdf_bias, deform, color], -1), training=False)
    else:
        v_pos, v_attrs = _mean_at_corners(coords, sdf + self.sdf_bias, deform, color, rv)
    del sdf, deform, color
    vid = (v_pos[:, 0] * rv + v_pos[:, 1]) * rv + v_pos[:, 2]              # sorted, because unique() sorts
    corners = cube_corners.to(coords)
    # A surface cell has a corner inside the object, and only the predicted corners can be inside.
    inside = v_pos[v_attrs[:, 0] < 0]
    parts = []
    for c in corners:
        q = inside - c
        q = q[((q >= 0) & (q < res)).all(1)]
        parts.append((q[:, 0] * res + q[:, 1]) * res + q[:, 2])
    cid = torch.unique(torch.cat(parts))
    del parts, inside
    cxyz = torch.stack([cid // res**2, cid // res % res, cid % res], 1)
    cv = ((cxyz[:, None, 0] + corners[None, :, 0]) * rv + cxyz[:, None, 1] + corners[None, :, 1]) * rv \
        + cxyz[:, None, 2] + corners[None, :, 2]
    i, hit = _lookup(vid, cv)
    neg = hit & (v_attrs[:, 0][i] < 0)
    keep = ~neg.all(1)                                                     # fully inside: no surface
    cid, cv = cid[keep], cv[keep]
    uv, cube_idx = torch.unique(cv, return_inverse=True)
    i, hit = _lookup(vid, uv)
    attrs = v_attrs[i] * hit[:, None]
    attrs[~hit, 0] = 1                                                     # empty space
    order = torch.argsort((coords[:, 0] * res + coords[:, 1]) * res + coords[:, 2])
    ids = ((coords[:, 0] * res + coords[:, 1]) * res + coords[:, 2])[order]
    i, hit = _lookup(ids, cid)
    w = weights[order[i]] * hit[:, None]
    uxyz = torch.stack([uv // rv**2, uv // rv % rv, uv % rv], 1)
    x = c2m.get_defomed_verts(uxyz, attrs[:, 1:4], res)
    fc = self.mesh_extractor
    fc._cube_ids = cid
    fc._get_case_id = types.MethodType(_case_id_sparse, fc)
    v, f, _, col = fc(voxelgrid_vertices=x, scalar_field=attrs[:, 0], cube_idx=cube_idx, resolution=res,
                      beta=w[:, :12], alpha=w[:, 12:20], gamma_f=w[:, 20], voxelgrid_colors=attrs[:, 4:], training=False)
    return c2m.MeshExtractResult(vertices=v, faces=f, vertex_attrs=col, res=res)


def patch_extractor():
    c2m.SparseFeatures2Mesh.__call__ = sparse_extract
    c2m.construct_dense_grid = lambda res, device="cuda": (torch.zeros(0), torch.zeros(0))


# ---------------------------------------------------------------- the mesh decoder for objects that do not fit
def warm_up(dec):
    """The sparse convolutions try out many GPU kernels on the first object they see and keep the fastest. On a big object
    that takes minutes, so let them choose on a tiny block. The choice is kept for the rest of the run."""
    g = torch.stack(torch.meshgrid(*[torch.arange(28, 36)] * 3, indexing="ij"), -1).reshape(-1, 3)
    xyz = torch.cat([torch.zeros(len(g), 1, dtype=torch.long), g], 1).int().cuda()
    with torch.no_grad():
        h = SparseTransformerBase.forward(dec, SparseTensor(coords=xyz, feats=torch.randn(len(g), dec.in_channels).cuda()))
        for block in dec.upsample:
            h = block(h)


def decode_mesh_in_ram(dec, slat):
    """Same steps as SLatMeshDecoder.forward. The last upsampling keeps one branch on the GPU at a time, and the surface
    is extracted on the CPU. Slower, so it is only used after the normal way ran out of memory."""
    h = SparseTransformerBase.forward(dec, slat)
    first, last = dec.upsample
    h = first(h)
    torch.cuda.empty_cache()
    skip = last.skip_connection(last.sub(h)).feats.cpu()
    torch.cuda.empty_cache()
    h = last.sub(last.act_layers(h))
    for layer in last.out_layers:
        h = layer(h)
        torch.cuda.empty_cache()
    coords, feats = h.coords.cpu(), h.feats.cpu()
    del h
    feats += skip
    del skip
    torch.cuda.empty_cache()
    lin = dec.out_layer
    feats = torch.cat([torch.nn.functional.linear(f.cuda().to(slat.dtype), lin.weight, lin.bias).cpu()
                       for f in feats.split(200_000)])
    ex = dec.mesh_extractor
    for part in (ex, ex.mesh_extractor):
        part.device = "cpu"
        for k, v in vars(part).items():
            if torch.is_tensor(v):
                setattr(part, k, v.cpu())
    torch.cuda.empty_cache()
    torch.unique = _unique_pairs
    try:
        with torch.device("cpu"):              # the pipeline makes new tensors on the GPU by default
            return [ex(types.SimpleNamespace(coords=coords, feats=feats), training=False)]
    finally:
        torch.unique = _torch_unique


# ---------------------------------------------------------------- staged pipeline
def gb(x):
    return x / 2**30


class LowMemPipeline(InferencePipelinePointMap):
    def __init__(self, raw, parts, steps=STEPS, dtype="float16"):
        cfg = OmegaConf.load(Path(raw) / "pipeline.yaml")
        self.parts, self.stats = Path(parts), {}
        self.device = torch.device("cuda")
        self.rendering_engine, self.compile_model, self.decode_formats = "pytorch3d", False, ["mesh"]
        self.depth_model = self.clip_pointmap_beyond_scale = None
        self.layout_post_optimization_method = self.layout_post_optimization_method_GS = None
        self.ss_condition_input_mapping = self.slat_condition_input_mapping = []
        # Meta's defaults plus what pipeline.yaml overrides; the notebook used the same.
        self.ss_inference_steps = self.slat_inference_steps = steps
        self.ss_cfg_strength, self.ss_cfg_strength_pm = cfg.get("ss_cfg_strength", 7), cfg.get("ss_cfg_strength_pm", 0.0)
        self.slat_cfg_strength = cfg.get("slat_cfg_strength", 5)
        self.downsample_ss_dist = 0
        self.dtype = self.shape_model_dtype = self._get_dtype(dtype)
        self.pose_decoder = self.init_pose_decoder(None, cfg.pose_decoder_name)
        self.ss_preprocessor, self.slat_preprocessor = instantiate(cfg.ss_preprocessor), instantiate(cfg.slat_preprocessor)
        self.slat_mean, self.slat_std = torch.tensor(list(cfg.slat_mean)).cuda(), torch.tensor(list(cfg.slat_std)).cuda()
        self.models, self.condition_embedders, self.warm = {}, {}, False

    def load(self, name):
        t = time.time()
        m = torch.load(self.parts / f"{name}.pt", map_location="cuda", mmap=True, weights_only=False, pickle_module=dill)
        for x in m.modules():
            if hasattr(x, "_random_generator"):
                x._random_generator = torch.default_generator
        print(f"    {name}: loaded in {time.time() - t:.1f}s, {gb(torch.cuda.memory_allocated()):.2f} GB on GPU", flush=True)
        return m

    def free(self):
        self.models, self.condition_embedders = {}, {}
        gc.collect(); torch.cuda.empty_cache()

    def stage(self, name, fn):
        torch.cuda.reset_peak_memory_stats(); t = time.time()
        r = fn()
        torch.cuda.synchronize()
        self.stats[name] = {"s": round(time.time() - t, 1), "peak_gb": round(gb(torch.cuda.max_memory_allocated()), 2),
                            "reserved_gb": round(gb(torch.cuda.max_memory_reserved()), 2)}
        print(f"  {name}: {self.stats[name]}", flush=True)
        return r

    def encode(self, name, inputs):
        def go():
            e = self.load(name)
            with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
                return e(**inputs)
        tok = self.stage(name, go)
        gc.collect(); torch.cuda.empty_cache()
        return tok

    def sample_sparse_structure(self, d, **kw):
        tok = self.encode("ss_cond", d)
        def go():
            self.models = {"ss_generator": self.load("ss_gen"), "ss_decoder": self.load("ss_dec")}
            self.condition_embedders = {"ss_condition_embedder": lambda *a, **k: tok}
            return InferencePipelinePointMap.sample_sparse_structure(self, d, **kw)
        r = self.stage("ss_gen", go)
        self.free()
        self.stats["voxels"] = int(len(r["coords"]))
        return r

    def sample_slat(self, d, coords, **kw):
        tok = self.encode("slat_cond", d)
        def go():
            self.models = {"slat_generator": self.load("slat_gen")}
            self.condition_embedders = {"slat_condition_embedder": lambda *a, **k: tok}
            return InferencePipelinePointMap.sample_slat(self, d, coords, **kw)
        r = self.stage("slat_gen", go)
        self.free()
        return r

    def decode_slat(self, slat, formats):
        def go():
            self.models = {"slat_decoder_mesh": self.load("mesh_dec")}
            if not self.warm:
                warm_up(self.models["slat_decoder_mesh"])
                self.warm = True
            return InferencePipelinePointMap.decode_slat(self, slat, ["mesh"])
        try:
            r = self.stage("mesh_dec", go)
        except torch.cuda.OutOfMemoryError:
            r = None
        self.free()                                # outside the except block, which still holds the failed tensors
        if r is None:
            print("  does not fit on the GPU: doing the last step in normal memory", flush=True)
            def slow():
                with torch.no_grad():
                    return {"mesh": decode_mesh_in_ram(self.load("mesh_dec"), slat)}
            r = self.stage("mesh_dec_ram", slow)
            self.stats["ram_peak_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
            self.free()
        return r

    def postprocess_slat_output(self, outputs, *a, **k):
        m = outputs["mesh"][0]
        outputs["raw_mesh"] = {"vertices": m.vertices.float().cpu().numpy(), "faces": m.faces.cpu().numpy().astype(np.int32),
                               "colors": m.vertex_attrs[:, :3].float().clamp(0, 1).cpu().numpy()}
        outputs["glb"] = None
        return outputs


patch_extractor()
