"""FIGURE 1 -- how iron becomes visible, and what QSM has to undo.

Coraline asked for a schematic on the mechanism paragraph of the Introduction.
The point the figure has to make is that there are TWO directions:

  forward (physics):  susceptibility -> field perturbation -> accumulated phase
  inverse (QSM):      measured phase -> field -> susceptibility

and that the inverse direction is the hard one, because the dipole kernel
vanishes on a cone at the magic angle so some spatial patterns leave no trace
in the data at all.

The field panel is a REAL dipole field computed with the same kernel used in the
solver, not a drawing, so the figure and the method agree with each other.

Writes: results/degrade/fig1_schematic_chain.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Circle

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "degrade")

INK, BLUE, RED, GREY = "#1a1a1a", "#123f8c", "#c0392b", "#777777"
N = 192


def dipole_field(chi, b0dir=(0.0, 1.0)):
    """Field of a 2-D susceptibility slice through the standard kernel."""
    ky = np.fft.ifftshift(np.arange(-(N // 2), N - N // 2))
    KX, KY = np.meshgrid(ky, ky, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    kb = KX * b0dir[0] + KY * b0dir[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        D = 1.0 / 3.0 - (kb ** 2) / K2
    D[K2 == 0] = 0.0
    return np.real(np.fft.ifftn(D * np.fft.fftn(chi)))


# a compact paramagnetic source, as a deep-grey-matter nucleus would be
gx, gy = np.meshgrid(np.arange(N) - N / 2, np.arange(N) - N / 2, indexing="ij")
r = np.sqrt(gx ** 2 + gy ** 2)
chi = np.where(r <= 14, 1.0, 0.0)
fld = dipole_field(chi)

fig = plt.figure(figsize=(13.2, 6.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.62], hspace=0.42, wspace=0.28)

# ---------------------------------------------------------------- (a) source
ax = fig.add_subplot(gs[0, 0])
ax.imshow(chi.T, cmap="gray_r", origin="lower", vmin=0, vmax=1.6)
ax.add_patch(Circle((N / 2, N / 2), 14, fill=False, color=RED, lw=1.6))
rng = np.random.default_rng(7)
na = 30
aa = rng.uniform(0, 2 * np.pi, na)
rr = 12.0 * np.sqrt(rng.uniform(0, 1, na))
ax.plot(N / 2 + rr * np.cos(aa), N / 2 + rr * np.sin(aa), ".", color=RED,
        ms=4.0)
ax.set_title("(a)  Iron in tissue", fontsize=11.5, loc="left")
ax.text(0.5, -0.12, "paramagnetic — magnetises\nin the scanner's field",
        transform=ax.transAxes, ha="center", va="top", fontsize=9.5, color=GREY)
ax.set_xticks([]); ax.set_yticks([])
ax.annotate("", xy=(N * 0.5, N * 0.97), xytext=(N * 0.5, N * 0.03),
            arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4, alpha=0.5))
ax.text(N * 0.53, N * 0.90, "B$_0$", color=BLUE, fontsize=11, fontweight="bold")

# ------------------------------------------------------------- (b) the field
ax = fig.add_subplot(gs[0, 1])
v = np.percentile(np.abs(fld), 99.6)
im = ax.imshow(fld.T, cmap="RdBu_r", origin="lower", vmin=-v, vmax=v)
ax.contour(fld.T, levels=np.linspace(-v, v, 13), colors="k", linewidths=0.35,
           alpha=0.45)
ax.set_title("(b)  It distorts the field", fontsize=11.5, loc="left")
ax.text(0.5, -0.12, "the perturbation reaches\nwell beyond the source",
        transform=ax.transAxes, ha="center", va="top", fontsize=9.5, color=GREY)
ax.set_xticks([]); ax.set_yticks([])

# --------------------------------------------------------- (c) spins precess
ax = fig.add_subplot(gs[0, 2])
ax.set_aspect("equal"); ax.axis("off")
for k, (cx, lab, extra, col) in enumerate(
        [(0.30, "outside", 0.0, GREY), (0.72, "inside", 0.55, RED)]):
    ax.add_patch(Circle((cx, 0.60), 0.16, fill=False, color=INK, lw=1.2))
    th = 1.15 + extra
    ax.annotate("", xy=(cx + 0.145 * np.cos(th), 0.60 + 0.145 * np.sin(th)),
                xytext=(cx, 0.60),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0))
    ax.text(cx, 0.38, lab, ha="center", fontsize=10, color=col)
ax.annotate("", xy=(0.72, 0.86), xytext=(0.30, 0.86),
            arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1))
ax.text(0.51, 0.90, "phase difference", ha="center", fontsize=9.5)
ax.text(0.51, 0.22, "precession rate ∝ local field", ha="center", fontsize=9.5,
        color=GREY)
ax.set_xlim(0.05, 0.97); ax.set_ylim(0.14, 1.02)
ax.set_title("(c)  Spins precess at\n      different rates", fontsize=11.5,
             loc="left")

# ------------------------------------------------- (d) phase accumulates with TE
ax = fig.add_subplot(gs[0, 3])
te = np.linspace(0, 40, 100)
ax.plot(te, 0.0135 * te, "-", color=GREY, lw=2.2, label="outside")
ax.plot(te, 0.0290 * te, "-", color=RED, lw=2.2, label="inside")
for t in [4.2, 14.2, 24.2, 34.2]:
    ax.plot([t, t], [0, 0.029 * t], ":", color=INK, lw=0.7)
    ax.plot(t, 0.029 * t, "o", color=RED, ms=4)
    ax.plot(t, 0.0135 * t, "o", color=GREY, ms=4)
ax.set_xlabel("echo time (ms)", fontsize=10)
ax.set_ylabel("phase (rad)", fontsize=10)
ax.set_title("(d)  Phase, measured", fontsize=11.5, loc="left")
ax.legend(fontsize=9, loc="upper left", frameon=False)
ax.grid(alpha=0.25)

# ------------------------------------------------------- the two chain arrows
axb = fig.add_subplot(gs[1, :]); axb.axis("off")
axb.set_xlim(0, 1); axb.set_ylim(0, 1)

boxes = [(0.09, "χ\nsusceptibility"), (0.37, "ΔB\nfield perturbation"),
         (0.65, "φ\nsignal phase")]
for x, lab in boxes:
    axb.text(x, 0.60, lab, ha="center", va="center", fontsize=11.5,
             bbox=dict(boxstyle="round,pad=0.55", fc="#eef2fa", ec=BLUE,
                       lw=1.3))

for x0, x1 in [(0.09, 0.37), (0.37, 0.65)]:
    axb.add_patch(FancyArrowPatch((x0 + 0.075, 0.72), (x1 - 0.075, 0.72),
                                  arrowstyle="-|>", mutation_scale=17,
                                  color=BLUE, lw=1.8))
    axb.add_patch(FancyArrowPatch((x1 - 0.075, 0.46), (x0 + 0.075, 0.46),
                                  arrowstyle="-|>", mutation_scale=17,
                                  color=RED, lw=1.8, linestyle="--"))

axb.text(0.37, 0.83, "FORWARD — the physics", ha="center", fontsize=10.5,
         color=BLUE, fontweight="bold")
axb.text(0.37, 0.31, "INVERSE — what QSM must undo", ha="center", fontsize=10.5,
         color=RED, fontweight="bold")

axb.text(0.90, 0.53,
         "The inverse step is ill-posed:\n"
         "the dipole kernel vanishes on a cone\n"
         "at 54.7° to B$_0$ — the magic angle —\n"
         "so those patterns leave no trace\n"
         "in the data at any SNR.",
         ha="center", va="center", fontsize=9.5,
         bbox=dict(boxstyle="round,pad=0.5", fc="#fdf3f2", ec=RED, lw=1.0))

fig.savefig(os.path.join(OUT, "fig1_schematic_chain.png"), dpi=150,
            bbox_inches="tight", facecolor="white")
print("wrote", os.path.join(OUT, "fig1_schematic_chain.png"))
