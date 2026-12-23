"""The sparse surface extraction must give exactly the mesh Meta's dense one gives. CPU, small grid."""
import types, torch
from sam3d_objects.model.backbone.tdfy_dit.representations.mesh import cube2mesh as c2m
dense = c2m.SparseFeatures2Mesh.__call__
grid = c2m.construct_dense_grid
import lowmem
c2m.construct_dense_grid = grid
R = 32
for seed in range(6):
    torch.manual_seed(seed)
    e = c2m.SparseFeatures2Mesh(device="cpu", res=R, use_color=True)
    g = torch.stack(torch.meshgrid(*[torch.arange(R)] * 3, indexing="ij"), -1).reshape(-1, 3)
    r = (g - R / 2 + torch.randn(3) * 3).float().norm(dim=1)
    # a shell of cells, some missing, some touching the border, with noisy values: many ambiguous cases
    c = g[(r > 7) & (r < (13 if seed % 2 else 20)) & (torch.rand(len(g)) > 0.1)]
    c = c[torch.randperm(len(c))]
    f = torch.randn(len(c), e.feats_channels)
    f[:, :8] = f[:, :8] * (0.3 + seed * 0.2) + ((c - R / 2).float().norm(dim=1) - 10)[:, None] * 0.2
    x = types.SimpleNamespace(coords=torch.cat([torch.zeros(len(c), 1, dtype=torch.long), c], 1).int(), feats=f)
    a = dense(e, types.SimpleNamespace(coords=x.coords.long(), feats=f.clone()))
    b = lowmem.sparse_extract(e, types.SimpleNamespace(coords=x.coords, feats=f.clone()))
    assert torch.equal(a.faces, b.faces), "faces differ"
    d = (a.vertices - b.vertices).abs().max().item(), (a.vertex_attrs - b.vertex_attrs).abs().max().item()
    print(f"seed {seed}: {len(c)} cells, {len(a.faces)} faces identical, max vertex/colour difference {d}")
    assert max(d) < 1e-5
print("ok")
