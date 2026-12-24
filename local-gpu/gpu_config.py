"""Settings that depend on the graphics card, chosen by themselves. The only place where they are decided.

  python gpu_config.py                   shows the card and the settings
  python gpu_config.py --get torch_win   one value, for the setup scripts

Software goes by the card's generation, memory limits by its memory and by what other programs leave free. What a room looks
like does not depend on the card: every card uses the same models, photo size and number of steps.
Needs only Python, because it also runs before anything is installed, on Windows and in WSL.
"""
import json, shutil, subprocess, sys

GB = 1024                    # nvidia-smi counts in MiB
SHAPES_MIN_GB = 5.5          # SAM 3D was made to fit a 6 GB card; smaller ones were never tried
WORDS_MIN_GB = 5.5           # the same for the model that suggests search words (4.4 GB)
TESTED_LIMIT_GB = 5.0        # SAM 3D's limit on the 6 GB card it was tested on
LOW_FREE_GB = 4.0            # less than this free: tell the person to close something


def software(compute_cap):
    """Versions that fit together and support this card. RTX 50 cards (12.x) need PyTorch for CUDA 12.8 or newer."""
    if compute_cap >= 12:
        return {"torch_win": "2.8.0", "vision_win": "0.23.0", "cuda_win": "cu128",
                "torch_wsl": "2.8.0", "vision_wsl": "0.23.0", "cuda_wsl": "cu128", "kaolin": "0.18.0", "spconv": "spconv-cu126"}
    return {"torch_win": "2.8.0", "vision_win": "0.23.0", "cuda_win": "cu126",
            "torch_wsl": "2.5.1", "vision_wsl": "0.20.1", "cuda_wsl": "cu121", "kaolin": "0.17.0", "spconv": "spconv-cu121"}


def shape_limit_gb(total_gb, free_gb):
    """How much GPU memory SAM 3D may take. 1 GB stays for Windows, and what other programs hold is not counted as free.
    A 6 GB card always gets the limit it was tested with. An object that needs more is finished in normal memory."""
    limit = min(total_gb - 1.0, free_gb - 0.3)
    if total_gb >= SHAPES_MIN_GB:
        limit = max(limit, min(TESTED_LIMIT_GB, total_gb - 0.9))
    return round(max(limit, 1.0), 1)


def settings(name, compute_cap, total_gb, free_gb):
    return {"gpu": name, "compute_cap": compute_cap, "total_gb": round(total_gb, 1), "free_gb": round(free_gb, 1),
            "shapes": total_gb >= SHAPES_MIN_GB, "word_list": total_gb >= WORDS_MIN_GB,
            "shape_limit_gb": shape_limit_gb(total_gb, free_gb), "low_memory": free_gb < min(LOW_FREE_GB, total_gb - 1.0),
            **software(compute_cap)}


def read(line):
    """One line of nvidia-smi to settings. The name comes last, since it is free text."""
    cap, total, free, name = [x.strip() for x in line.split(",", 3)]
    return settings(name, float(cap), float(total) / GB, float(free) / GB)


def detect():
    """Settings for this PC's first NVIDIA card as it is right now, or None if there is none."""
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"      # WSL does not always have it on the path
    try:
        out = subprocess.run([smi, "--query-gpu=compute_cap,memory.total,memory.free,name", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
        return read(out.stdout.splitlines()[0]) if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def describe(s):
    return (f"{s['gpu']}, {s['total_gb']:g} GB ({s['free_gb']:g} GB free). "
            + (f"SAM 3D may use {s['shape_limit_gb']:g} GB." if s["shapes"] else "Too small for SAM 3D: objects get simple shapes."))


if __name__ == "__main__":
    found = detect()
    if not found:
        sys.exit("No NVIDIA GPU found. Install or update the NVIDIA driver.")
    if len(sys.argv) == 3 and sys.argv[1] == "--get":
        print(found[sys.argv[2]])
    else:
        print(describe(found)); print(json.dumps(found, indent=2))
