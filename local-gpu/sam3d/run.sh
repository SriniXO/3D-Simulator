cd "$(dirname "$0")"; bash wsl.sh room_meshes.py "$@" 2>&1 | grep --line-buffered -v "INFO \|WARNING"
