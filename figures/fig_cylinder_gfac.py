"""FIGURE 3 -- the cylinder internal-field relation, and where the tubes sit on it.

Coraline asked for a figure on the passage describing how the geometric factor
runs from +1/3 for a cylinder along the field to -1/6 for one across it. This
figure does three jobs at once:

  (a) shows the geometry, and that the internal field is UNIFORM -- which is
      what makes the measurement possible without an inversion, and also what
      makes it harmonic and therefore invisible to SHARP;
  (b) plots the geometric factor against angle, marking the magic angle where
      it passes through zero;
  (c) puts the six measured tube angles on that curve, which is what makes the
      sign test in the results a prediction rather than an observation: the two
      groups sit on opposite sides of the zero crossing.

Angles are the MEASURED values from results/gd/tube_axes.json, not the values
assumed at build time.

Writes: results/degrade/fig3_cylinder_gfac.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

GD = os.path.join(PROJECT_ROOT, "results", "gd")
OUT = os.path.join(PROJECT_ROOT, "results", "degrade")

BLUE, RED, GREY, INK = "#123f8c", "#c0392b", "#8a8a8a", "#1a1a1a"
MAGIC = np.degrees(np.arccos(np.sqrt(1.0 / 3.0)))


def gfac(deg):
    return (3 * np.cos(np.radians(deg)) ** 2 - 1) / 6


ax_json = json.load(open(os.path.join(GD, "tube_axes.json")))
if isinstance(ax_json, dict):
    tubes = [(k, v["theta_new"], v["gfac_new"]) for k, v in ax_json.items()]
else:
    tubes = [(t["tube"], t["theta_new"], t["gfac_new"]) for t in ax_json]
tubes.sort()
print(f"{'tube':>5} {'theta':>8} {'gfac':>9}")
for L, th, g in tubes:
    print(f"{L:>5} {th:8.2f} {g:+9.4f}")

fig = plt.figure(figsize=(12.6, 5.4))
gs = fig.add_gridspec(1, 2, width_ratios=[0.85, 1.25], wspace=0.26)

# ------------------------------------------------------------- (a) geometry
ax = fig.add_subplot(gs[0, 0])
ax.set_aspect("equal"); ax.axis("off")
ax.set_xlim(-1.15, 1.35); ax.set_ylim(-1.15, 1.25)

# B0 arrow
ax.add_patch(FancyArrowPatch((-0.95, -0.95), (-0.95, 1.05), arrowstyle="-|>",
                             mutation_scale=16, color=BLUE, lw=2.0))
ax.text(-0.88, 1.02, "B$_0$", color=BLUE, fontsize=13, fontweight="bold")

# tilted cylinder
th = 37.0
u = np.array([np.sin(np.radians(th)), np.cos(np.radians(th))])
n = np.array([-u[1], u[0]])
L, R = 1.02, 0.24
corners = [u * L + n * R, u * L - n * R, -u * L - n * R, -u * L + n * R]
ax.add_patch(Polygon(corners, closed=True, fc="#fde9e7", ec=RED, lw=1.8))

# axis line and the angle it makes with B0
ax.plot([-u[0] * L, u[0] * L], [-u[1] * L, u[1] * L], "--", color=RED, lw=1.2)
arc = np.linspace(np.pi / 2, np.pi / 2 - np.radians(th), 60)
ax.plot(0.44 * np.cos(arc), 0.44 * np.sin(arc), "-", color=INK, lw=1.2)
ax.text(0.20, 0.52, "θ", fontsize=14, color=INK)
ax.plot([0, 0], [0, 0.92], ":", color=BLUE, lw=1.2)

# uniform interior
for s in np.linspace(-0.62, 0.62, 7):
    p = u * s
    ax.add_patch(FancyArrowPatch(tuple(p - n * 0.10), tuple(p + n * 0.10),
                                 arrowstyle="-", color=RED, lw=1.0, alpha=0.45))
ax.text(0.62, -0.72,
        "field inside is UNIFORM\n"
        r"$\Delta B/B_0 = \frac{\Delta\chi}{6}(3\cos^2\theta - 1)$",
        ha="center", fontsize=10.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.45", fc="#fdf3f2", ec=RED, lw=1.0))
ax.set_title("(a)  A cylinder at angle θ to the field", fontsize=11.5,
             loc="left")

# ------------------------------------------------- (b) geometric factor curve
ax = fig.add_subplot(gs[0, 1])
d = np.linspace(0, 90, 400)
ax.plot(d, gfac(d), "-", color=INK, lw=2.2, zorder=3)
ax.axhline(0, color=GREY, lw=1.0)
ax.axvline(MAGIC, color=GREY, ls="--", lw=1.3)
ax.text(MAGIC + 1.2, 0.245, f"magic angle\n{MAGIC:.1f}°", fontsize=9.8,
        color=GREY)

ax.axhspan(0, 0.36, color=RED, alpha=0.05)
ax.axhspan(-0.20, 0, color=BLUE, alpha=0.05)
ax.text(3, 0.30, "positive — field raised inside", fontsize=9.2, color=RED)
ax.text(3, -0.155, "negative — field lowered inside", fontsize=9.2, color=BLUE)

# the two layers cluster tightly in angle, so labels are fanned out by hand
OFF = {"A": (-21, -4), "B": (-4, -21), "C": (15, -15),
       "D": (-22, 4), "E": (-4, 18), "F": (17, 5)}
for L, t, g in tubes:
    col = RED if g > 0 else BLUE
    ax.plot(t, g, "o", ms=9, color=col, mec="white", mew=1.3, zorder=5)
    ax.annotate(L, (t, g), textcoords="offset points", xytext=OFF[L],
                ha="center", fontsize=10.5, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.7,
                                shrinkA=1, shrinkB=4))

ax.plot([], [], "o", color=RED, label="tubes D, E, F  (≈ 37°)")
ax.plot([], [], "o", color=BLUE, label="tubes A, B, C  (63–68°)")
ax.legend(fontsize=9.5, loc="center right", frameon=True, framealpha=0.95)

ax.set_xlabel("angle between cylinder axis and B$_0$  (degrees)", fontsize=11)
ax.set_ylabel("geometric factor  (3cos²θ − 1)/6", fontsize=11)
ax.set_title("(b)  The two tube groups fall on opposite sides of zero",
             fontsize=11.5, loc="left")
ax.set_xlim(0, 90); ax.set_ylim(-0.20, 0.36)
ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
ax.grid(alpha=0.25)
ax.text(88, 0.335, "+1/3 when parallel", ha="right", fontsize=9, color=GREY)
ax.text(88, -0.175, "−1/6 when perpendicular", ha="right", fontsize=9,
        color=GREY)

fig.savefig(os.path.join(OUT, "fig3_cylinder_gfac.png"), dpi=150,
            bbox_inches="tight", facecolor="white")
print("\nwrote", os.path.join(OUT, "fig3_cylinder_gfac.png"))
