"""FIGURE 2 -- the two experimental arms, end to end.

Coraline asked for a methods flowchart. The job of this figure is to show, in
one glance, that there are two INDEPENDENT arms which bound different things:

  simulation  isolates the inversion, because the data are perfect and the
              answer is prescribed exactly
  phantom     bounds what real hardware achieves, with a real background field

and that the phantom arm carries four controls which test the measurement
rather than the sample.

Writes: results/degrade/fig2_methods_flow.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "degrade")

BLUE, BLUE_F = "#123f8c", "#e8eefa"
ORNG, ORNG_F = "#a8521f", "#fbeee4"
GREEN, GREEN_F = "#2e6b45", "#e8f2ec"
GREY, INK = "#8a8a8a", "#1a1a1a"

fig, ax = plt.subplots(figsize=(13.4, 9.0))
ax.set_xlim(0, 100); ax.set_ylim(-3, 100); ax.axis("off")


def box(x, y, w, h, text, ec, fc, fs=9.6, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.4,rounding_size=1.1",
                                ec=ec, fc=fc, lw=1.4))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.45)


def arrow(x0, y0, x1, y1, col=INK, lw=1.5):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=15, color=col, lw=lw,
                                 shrinkA=1, shrinkB=1))


# ================================================================== headers
ax.text(25, 96.5, "ARM 1 — SIMULATION", ha="center", fontsize=12.5,
        color=BLUE, fontweight="bold")
ax.text(25, 92.6, "exact ground truth, no hardware", ha="center", fontsize=9.5,
        color=GREY, style="italic")
ax.text(74, 96.5, "ARM 2 — PHANTOM", ha="center", fontsize=12.5, color=ORNG,
        fontweight="bold")
ax.text(74, 92.6, "known chemistry, real hardware at 3 T", ha="center",
        fontsize=9.5, color=GREY, style="italic")
ax.plot([49.5, 49.5], [-1, 90], ":", color=GREY, lw=1.2)

# =================================================================== arm 1
BH = 7.2
S = [(86.0, "QSM Challenge 2.0 phantom\ntrue nigral χ known exactly"),
     (74.6, "Resample 1 mm → 2 mm\n(2×2×2 box average)"),
     (63.2, "Add complex Gaussian noise\nper echo, σ anchored to 2.70 ppb"),
     (51.8, "Dipole inversion\n(from scratch, λ frozen at 3×10⁻⁴)"),
     (40.4, "Recovery = mean recon / mean true")]
for y, t in S:
    box(25, y, 40, BH, t, BLUE, BLUE_F)
for i in range(len(S) - 1):
    arrow(25, S[i][0] - BH / 2 - 0.4, 25, S[i + 1][0] + BH / 2 + 0.4, BLUE)

box(25, 27.0, 40, 9.6,
    "SNR-MATCHED CONTROL\n1 mm at the 2 mm condition's SNR —\n"
    "resolution varies, nothing else does",
    GREEN, GREEN_F, fs=9.4, bold=True)
arrow(25, 36.4, 25, 32.2, GREEN)

ax.text(25, 16.5, "bounds the COST OF THE INVERSION in isolation",
        ha="center", fontsize=10, color=BLUE, fontweight="bold")
ax.text(25, 11.8, "perfect data, known answer —\n"
                  "any shortfall is the reconstruction",
        ha="center", fontsize=8.8, color=GREY, style="italic", linespacing=1.4)

# =================================================================== arm 2
PH = 7.0
P = [(86.0, "Six gadolinium tubes, 0–1 mM\none tube matched to nigral χ"),
     (76.0, "3 T spoiled multi-echo GRE\n8 echoes, 1 mm isotropic, bipolar"),
     (66.0, "Temporal unwrap along TE\n(no spatial operator)"),
     (56.0, "Field fit, odd/even echoes\nsplit and averaged"),
     (46.0, "Measure tube axes (SVD)\nmark walls on ⊥ cross-sections"),
     (36.0, "χ = [median(core) − mean(annulus)]\n÷ geometric factor")]
for y, t in P:
    box(74, y, 40, PH, t, ORNG, ORNG_F)
for i in range(len(P) - 1):
    arrow(74, P[i][0] - PH / 2 - 0.4, 74, P[i + 1][0] + PH / 2 + 0.4, ORNG)

ax.text(74, 27.0, "CONTROLS — testing the measurement, not the sample",
        ha="center", fontsize=9.8, color=GREEN, fontweight="bold")
arrow(74, 32.1, 74, 29.0, GREEN)

ctrl = ["Synthetic cylinder\nof known χ", "Reference\nplacement sweep",
        "400 re-marking\nrealisations", "R2* estimator\nbias test"]
for i, c in enumerate(ctrl):
    box(56.2 + i * 11.9, 19.5, 11.2, 7.6, c, GREEN, GREEN_F, fs=8.0)

box(74, 8.5, 40, 5.6,
    "ESPIRiT coil combination from raw k-space —\n"
    "the vendor reconstruction independently checked",
    GREEN, GREEN_F, fs=8.6)

ax.text(74, 1.5, "bounds what REAL HARDWARE achieves, end to end",
        ha="center", fontsize=10, color=ORNG, fontweight="bold")

fig.savefig(os.path.join(OUT, "fig2_methods_flow.png"), dpi=150,
            bbox_inches="tight", facecolor="white")
print("wrote", os.path.join(OUT, "fig2_methods_flow.png"))
