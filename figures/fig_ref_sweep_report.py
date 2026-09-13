"""Report version of the reference-placement sweep (Figure 8).

Reads the numbers already computed by gd_ref_sweep.py and re-draws them for the
report: only the wall-marked core series (the one the report actually uses), the
valid reference range shaded, and no in-plot title -- the caption carries it.

Reads:  results/gd/ref_sweep.json
Writes: results/gd/fig_ref_sweep_report.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "gd")
VALID_MAX = 8.0          # rings beyond this begin to reach the neighbouring tubes
RED, INK = "#c0392b", "#222222"


def main():
    d = json.load(open(os.path.join(OUT, "ref_sweep.json")))
    gaps = np.array(d["gaps"])
    tubes = d["tubes"]

    fig, axs = plt.subplots(2, 3, figsize=(12.0, 6.2), sharex=True)

    for a, L in zip(axs.ravel(), "ABCDEF"):
        t = tubes[L]
        y = np.array(t["series"]["wall core"], dtype=float)
        true = t["true"]

        a.axvspan(gaps[0] - 0.4, VALID_MAX, color="#000000", alpha=0.045, lw=0)
        a.axhline(0.0, color="#999999", lw=0.8)
        a.axhline(true, color=INK, ls=":", lw=1.6,
                  label=f"true {true:.3f} ppm")
        a.plot(gaps, y, "-", marker="o", ms=4, lw=1.7, color=RED,
               label="measured")

        nigra = (L == "D")
        a.set_title(f"{L}   {t['gd']:g} mM" + ("   (nigra-matched)" if nigra else ""),
                    fontsize=10, fontweight="bold" if nigra else "normal")
        for sp in a.spines.values():
            sp.set_linewidth(1.8 if nigra else 0.8)
            sp.set_color(INK if nigra else "#999999")
        a.grid(alpha=0.25, lw=0.6)
        a.tick_params(labelsize=8)
        a.legend(fontsize=7.5, loc="best", framealpha=0.9)

    for a in axs[1]:
        a.set_xlabel("reference annulus gap beyond the tube wall (mm)", fontsize=9)
    for a in axs[:, 0]:
        a.set_ylabel("measured $\\Delta\\chi$ (ppm)", fontsize=9)

    fig.tight_layout()
    p = os.path.join(OUT, "fig_ref_sweep_report.png")
    fig.savefig(p, dpi=150, facecolor="white")
    print("wrote", p)


if __name__ == "__main__":
    main()
