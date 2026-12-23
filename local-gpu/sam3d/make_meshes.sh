# SAM 3D Objects on every object of a room. From Git Bash: bash sam3d/make_meshes.sh <log name> <room.zip> <out folder> [options]
# Paths are relative to this folder. Options are those of room_meshes.py. Also logs whole-GPU memory.
cd "$(dirname "$0")"; L=$1; shift
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$L.gpu" & S=$!
MSYS_NO_PATHCONV=1 wsl -d "${WSL_DISTRO:-Ubuntu}" -- bash "/mnt$(pwd)/run.sh" "$@" > "$L.log" 2>&1; echo RUN_EXIT >> "$L.log"; kill $S
