"""FIGURES 1 and 5 for the report, built from the stored sweep results.

FIGURE 1  Susceptibility recovery against exact ground truth, as resolution,
          field strength and noise are varied. The SNR-matched condition is
          drawn apart from the rest because the whole resolution-versus-noise
          argument turns on it: it differs from 2 mm / 3 T in resolution ALONE.

FIGURE 5  The same experiment for R2*, beside the chi result. Susceptibility
          loses a quarter of its signal at 2 mm; R2* on identical data loses
          about one percent. That localises the loss to the dipole inversion
          rather than to the acquisition, the region of interest or the noise.

Recovery is reported per condition as mean(reconstructed)/mean(true), the
definition used in the merge. Note that 1 mm and 2 mm have DIFFERENT true means
(0.09036 vs 0.08387 ppm) because partial volume on resampling changes the true
value inside the region, so the two percentages are measured against different
denominators.

Reads:  results/degrade/summary.mat, results/degrade/r2s_sweep.json
Writes: results/degrade/fig1_digital_chi.png
        results/degrade/fig5_chi_vs_r2s.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

DEG = os.path.join(PROJECT_ROOT, "results", "degrade")
TRUE_1MM, TRUE_2MM = 0.09035655, 0.08387411

BLUE, ORANGE, GREEN, GREY = "#123f8c", "#c0562f", "#2e7d4f", "#666666"

ST = sio.loadmat(os.path.join(DEG, "summary.mat"), squeeze_me=True,
                 struct_as_record=False)["ST"]


def cond(key, true):
    c = getattr(ST, key)
    mb = float(np.atleast_1d(c.mb)[0]) / 1e3
    sd = float(np.atleast_1d(c.sd)[0]) / 1e3
    return dict(meas=true + mb, sd=sd, rec=100 * (true + mb) / true, true=true)


ROWS = [("1 mm, noiseless", "x1mm_clean", TRUE_1MM, 1),
        ("1 mm, 7 T", "x1mm_7T", TRUE_1MM, 1),
        ("1 mm, 3 T", "x1mm_3T", TRUE_1MM, 1),
        ("2 mm, noiseless", "x2mm_clean", TRUE_2MM, 2),
        ("2 mm, 7 T", "x2mm_7T", TRUE_2MM, 2),
        ("2 mm, 3 T", "x2mm_3T", TRUE_2MM, 2)]
MATCH = ("1 mm, SNR-matched\n(SNR 19, as at 2 mm)", "x1mm_3T_matched",
         TRUE_1MM, 1)

data = [(lbl, cond(k, t), res) for lbl, k, t, res in ROWS]
mlbl, mdat, _ = MATCH[0], cond(MATCH[1], MATCH[2]), 1

print(f"{'condition':34s} {'recovery':>9s}")
print("-" * 45)
for lbl, d, _ in data:
    print(f"{lbl:34s} {d['rec']:8.1f}%")
print(f"{'1 mm, SNR-matched':34s} {mdat['rec']:8.1f}%   <- the control")
print(f"\ncontrolled pair: 1 mm SNR-matched {mdat['rec']:.1f}% "
      f"vs 2 mm at the same SNR {cond('x2mm_3T', TRUE_2MM)['rec']:.1f}%")

# =========================================================== FIGURE 1
fig, ax = plt.subplots(figsize=(10.2, 6.4))
xs = np.arange(len(data))
for i, (lbl, d, res) in enumerate(data):
    col = BLUE if res == 1 else ORANGE
    ax.errorbar(i, d["rec"], yerr=100 * d["sd"] / d["true"], fmt="o", ms=11,
                color=col, mec="white", mew=1.4, capsize=5, elinewidth=1.8,
                zorder=5)
xm = len(data) + 0.6
ax.errorbar(xm, mdat["rec"], yerr=100 * mdat["sd"] / mdat["true"], fmt="D",
            ms=13, color=GREEN, mec="white", mew=1.5, capsize=5,
            elinewidth=1.8, zorder=6)

ax.axhline(100, color="k", ls="--", lw=1.3, zorder=3)
ax.text(xm + 0.35, 100.4, "exact truth", ha="right", fontsize=9.5)

ax.axhspan(85, 87, color=BLUE, alpha=0.10, zorder=0)
ax.axhspan(75.5, 77.5, color=ORANGE, alpha=0.10, zorder=0)
ax.text(-0.42, 86.3, "1 mm", fontsize=10, color=BLUE, fontweight="bold")
ax.text(-0.42, 76.7, "2 mm", fontsize=10, color=ORANGE, fontweight="bold")

# the controlled comparison
y2 = cond("x2mm_3T", TRUE_2MM)["rec"]
ax.annotate("", xy=(xm, mdat["rec"] - 0.6), xytext=(5, y2 + 0.6),
            arrowprops=dict(arrowstyle="<->", color=GREEN, lw=1.8))
ax.text((xm + 5) / 2, (mdat["rec"] + y2) / 2, "  resolution alone\n  (SNR held equal)",
        fontsize=9.5, color=GREEN, fontweight="bold", va="center")

ax.set_xticks(list(xs) + [xm])
ax.set_xticklabels([l for l, _, _ in data] + [mlbl], rotation=28, ha="right",
                   fontsize=9.5)
ax.set_ylabel("susceptibility recovered  (% of true)", fontsize=12)
ax.set_ylim(70, 104)
ax.set_xlim(-0.7, xm + 0.5)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
p1 = os.path.join(DEG, "fig1_digital_chi.png")
fig.savefig(p1, dpi=150)
print(f"\nwrote {p1}")

# =========================================================== FIGURE 5
R = json.load(open(os.path.join(DEG, "r2s_sweep.json")))
rows = R["rows"]
print("\nR2* recovery")
for r in rows:
    print(f"  {r['name']:30s} {r['recov']:6.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6), sharey=True)

ax = axes[0]
for i, (lbl, d, res) in enumerate(data):
    ax.bar(i, d["rec"], color=(BLUE if res == 1 else ORANGE), width=0.68,
           zorder=2)
ax.bar(len(data) + 0.4, mdat["rec"], color=GREEN, width=0.68, zorder=2)
for i, (lbl, d, res) in enumerate(data):
    ax.text(i, d["rec"] + 1.5, f"{d['rec']:.0f}", ha="center", fontsize=9.5)
ax.text(len(data) + 0.4, mdat["rec"] + 1.5, f"{mdat['rec']:.0f}", ha="center",
        fontsize=9.5)
ax.axhline(100, color="k", ls="--", lw=1.3, zorder=3)
ax.set_xticks(list(xs) + [len(data) + 0.4])
ax.set_xticklabels([l for l, _, _ in data] + ["1 mm, SNR-matched"],
                   rotation=32, ha="right", fontsize=9)
ax.set_ylabel("recovered  (% of true)", fontsize=12)
ax.set_title("Susceptibility", fontsize=12.5)
ax.set_ylim(0, 110)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
labs = [r["name"].replace(" (noiseless)", ", noiseless")
        .replace(" (SNR-matched)", ", SNR-matched") for r in rows]
recs = [r["recov"] for r in rows]
cols = [GREEN if "matched" in l else (BLUE if "1 mm" in l else ORANGE)
        for l in labs]
ax.bar(np.arange(len(labs)), recs, color=cols, width=0.68, zorder=2)
ax.set_xticks(np.arange(len(labs)))
ax.set_xticklabels(labs, rotation=32, ha="right", fontsize=9)
for i, v in enumerate(recs):
    ax.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=9.5)
ax.axhline(100, color="k", ls="--", lw=1.3, zorder=3)
ax.set_title("Relaxation rate R2*", fontsize=12.5)
ax.grid(alpha=0.3, axis="y")

fig.tight_layout()
p5 = os.path.join(DEG, "fig5_chi_vs_r2s.png")
fig.savefig(p5, dpi=150)
print(f"wrote {p5}")
