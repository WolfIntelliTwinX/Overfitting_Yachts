"""Shared colours, plot style, GIF export and results.json bookkeeping."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import io

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
BLUE, ORANGE, GREY, GREEN = "#2a78d6", "#eb6834", "#6b6b6b", "#1b9e77"  # colour-blind safe pair + neutrals
SYN = "SYNTHETIC DATA"

plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def save_fig(fig, name):
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_to_image(fig):
    fig.subplots_adjust(bottom=0.2, wspace=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE)


def save_gif(frames, name, ms=600, hold=6):
    """Saves frames as GIF; the last frame is repeated `hold` times so it stays visible."""
    ASSETS.mkdir(exist_ok=True)
    frames = list(frames) + [frames[-1]] * hold
    frames[0].save(ASSETS / name, save_all=True, append_images=frames[1:], duration=ms, loop=0)


def record(key, value):
    """Writes one value to assets/results.json (every README number comes from here)."""
    p = ASSETS / "results.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d[key] = value
    ASSETS.mkdir(exist_ok=True)
    p.write_text(json.dumps(d, indent=2, default=float))
