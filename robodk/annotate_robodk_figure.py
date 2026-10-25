"""
annotate_robodk_figure.py -- Builds Figure_RoboDK_Cell.png: the RoboDK scene
of cell_station_disassembly.rdk (screenshots/RoboDK_screenshot_3.png), with
the station-tree panel cropped out and the principal cell components labeled.
Font: Palatino Linotype if installed, otherwise TeX Gyre Pagella.

Author: Claudio Urrea (USACH).
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python_twin"))
from palatino_style import apply_palatino  # noqa: E402

apply_palatino()
# Same design as the original annotated figure (drawn at 14 in with 21 pt labels);
# here drawn at 7 in with 10.5 pt labels -- identical proportions -- so that it
# can be saved at 600 dpi. The manuscript scales the whole figure (width=0.50).
FONT = fm.FontProperties(family=plt.rcParams["font.serif"][0], weight="bold", size=10.5)

img = Image.open(os.path.join(HERE, "screenshots", "RoboDK_screenshot_3.png"))
W, H = img.size                       # 6870 x 5412 px
CROP_X0 = 1450                        # removes the station-tree panel on the left
img = img.crop((CROP_X0, 0, W, H))
CW, CH = img.size


def pt(x, y):
    """Original-screenshot pixel coordinates -> cropped-image coordinates."""
    return (x - CROP_X0, y)


# (point on the component, label position, text) -- original-image pixels
LABELS = [
    (pt(3956, 480),  pt(3956, -170), "UR10e 6-DoF collaborative manipulator"),
    (pt(3480, 2180), pt(2450, 1150), "Two-finger\nparallel gripper"),
    (pt(3760, 2470), pt(2350, 3300), "Fastener markers\non fixture plate"),
    (pt(4644, 1961), pt(5800, 1400), "Pedestal\n(robot riser)"),
    (pt(2924, 1980), pt(1880, 2560), "Inspection sensor\nand support post"),
    (pt(5504, 2200), pt(6050, 2950), "Parts bin\n(retrieved fasteners)"),
    (pt(4472, 2760), pt(5900, 3620), "Work table"),
    (pt(4128, 3900), pt(4750, 4700), "Safety perimeter\n(hazard-marked floor)"),
]

fig_w = 7
fig, ax = plt.subplots(figsize=(fig_w, fig_w * CH / CW), dpi=600)
ax.imshow(np.asarray(img))
ax.axis("off")
for xy, xytext, text in LABELS:
    ax.annotate(text, xy=xy, xytext=xytext, fontproperties=FONT,
                ha="center", va="center", color="black",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="black", lw=0.65, alpha=0.95),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0, mutation_scale=11,
                                shrinkA=1, shrinkB=3, connectionstyle="arc3,rad=0.08"))
ax.set_xlim(-260, CW + 260)           # side margins so no label is clipped
ax.set_ylim(CH, -420)                 # headroom for the top label
out = os.path.join(HERE, "..", "figures", "Figure_RoboDK_Cell.png")
plt.savefig(out, dpi=600, bbox_inches="tight", facecolor="white", pad_inches=0.03)
print("Wrote", os.path.abspath(out))
