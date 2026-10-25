"""
palatino_style.py -- Shared typography for every manuscript figure.

Uses Palatino Linotype when installed (Windows ships it by default); otherwise
falls back to TeX Gyre Pagella, a free metric-compatible Palatino clone
(registered from common TeX Live / MiKTeX locations if present).
"""
import glob
import os

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

PREFERRED = ["Palatino Linotype", "Palatino", "TeX Gyre Pagella", "URW Palladio L",
             "Book Antiqua", "P052", "serif"]

_SEARCH_DIRS = [
    "/usr/share/texmf/fonts/opentype/public/tex-gyre",
    "/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre",
    "/usr/share/fonts",
    os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Windows\Fonts"),
    r"C:\Windows\Fonts",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\MiKTeX\fonts\opentype\public\tex-gyre"),
]


def _register_fonts():
    for d in _SEARCH_DIRS:
        if not os.path.isdir(d):
            continue
        for pattern in ("texgyrepagella*.otf", "pala*.ttf", "PALA*.TTF"):
            for f in glob.glob(os.path.join(d, "**", pattern), recursive=True):
                try:
                    fm.fontManager.addfont(f)
                except Exception:
                    pass


def font_name():
    available = {f.name for f in fm.fontManager.ttflist}
    return next((f for f in PREFERRED if f in available), "serif")


def font_file(bold=False):
    """Path of the chosen font file (used for PIL/annotation text)."""
    name = font_name()
    weight = "bold" if bold else "normal"
    try:
        return fm.findfont(fm.FontProperties(family=name, weight=weight), fallback_to_default=True)
    except Exception:
        return None


def apply_palatino(base_size=11):
    _register_fonts()
    name = font_name()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [name] + PREFERRED,
        "mathtext.fontset": "custom",
        "mathtext.rm": name,
        "mathtext.it": f"{name}:italic",
        "mathtext.bf": f"{name}:bold",
        "font.size": base_size,
        "axes.titlesize": base_size + 1,
        "axes.labelsize": base_size,
        "xtick.labelsize": base_size - 1,
        "ytick.labelsize": base_size - 1,
        "legend.fontsize": base_size - 2,
        "axes.unicode_minus": False,
        "savefig.bbox": "tight",
    })
    return name
