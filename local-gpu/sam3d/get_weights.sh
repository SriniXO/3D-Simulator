#!/usr/bin/env bash
# Download only the SAM 3D Objects files that mesh-making needs. Needs HF_TOKEN (never written to disk).
set -euo pipefail
D="$HOME/sam3d/ckpt/raw"; mkdir -p "$D"; B=https://huggingface.co/facebook/sam-3d-objects/resolve/main/checkpoints
for f in pipeline.yaml ss_generator.yaml ss_decoder.yaml slat_generator.yaml slat_decoder_mesh.yaml slat_decoder_gs.yaml \
         ss_decoder.ckpt slat_decoder_mesh.ckpt slat_generator.ckpt ss_generator.ckpt; do
  [ -f "$D/$f" ] && continue
  curl -fsSL --retry 5 -C - -K - -o "$D/$f.part" "$B/$f" <<<"header = \"Authorization: Bearer $HF_TOKEN\""
  mv "$D/$f.part" "$D/$f"; echo "got $f $(stat -c %s "$D/$f")"
done
echo WEIGHTS_DONE
