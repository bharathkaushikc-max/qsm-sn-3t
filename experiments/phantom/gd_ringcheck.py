"""Where is the tube wall, relative to each mark -- and is the reference ring
inside the tube or outside it?

The internal-field method differences the ROI against a ring at r+2..r+5. That
only measures a susceptibility step if the ring is in AGAR. If the ring is still
inside the tube it carries the same internal field and the difference collapses
toward zero.

The marked radii span 3.07 to 6.00, so the ring sits at very different places
per tube. This checks, WITHOUT using the cylinder fit (which extrapolates too
far to be trusted), where the wall actually is around each mark.

R2* is the discriminator: the tubes run 0.4 to 16.6 Hz by concentration, agar is
its own value. A radial profile of R2* from the mark centre shows the wall as a
step.

Reads: results/gd/mid86.npz
Writes: results/gd/ringcheck.json, results/gd/fig_ringcheck.png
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

REG = {
    "A": ((55.83, 105.33, 56.0), 4.12, 0.0),
    "B": ((91.50,  95.67, 56.0), 6.00, 0.05),
    "C": ((108.17, 117.00, 56.0), 3.07, 0.125),
    "D": ((67.17,  80.00, 20.0), 4.67, 0.25),
    "E": ((86.83,  99.67, 20.0), 4.85, 0.5),
    "F": ((105.83, 115.00, 20.0), 4.45, 1.0),
}


def main():
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, tes = d["mag"].astype(np.float64), d["tes_ms"]
    N = mag.shape[:3]

    # voxelwise R2* by log-linear fit, weighted by magnitude (bright echoes lead)
    lg = np.log(np.maximum(mag, 1e-6))
    t = tes - tes.mean()
    w = mag ** 2
    Sw = w.sum(-1); Swx = (w * t).sum(-1); Swy = (w * lg).sum(-1)
    Swxx = (w * t * t).sum(-1); Swxy = (w * lg * t).sum(-1)
    den = Sw * Swxx - Swx ** 2
    r2s = -1e3 * np.where(np.abs(den) > 1e-12,
                          (Sw * Swxy - Swx * Swy) / np.where(den == 0, 1, den), 0)
    e1 = mag[..., 0]

    ii, jj, kk = np.indices(N)
    edges = np.arange(0, 16.5, 1.0)
    rows, prof = [], {}

    print(f"{'tube':>5} {'[Gd]':>6} {'marked r':>9} {'R2* core':>9} "
          f"{'R2* ring':>9} {'wall at':>8} {'ring is':>18}")
    print("-" * 74)

    for L, (c, r, gd) in REG.items():
        dist = np.sqrt((ii - c[0]) ** 2 + (jj - c[1]) ** 2 + (kk - c[2]) ** 2)
        med_r2s, med_e1, cnt = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (dist >= a) & (dist < b)
            cnt.append(int(m.sum()))
            med_r2s.append(float(np.median(r2s[m])) if m.sum() > 8 else np.nan)
            med_e1.append(float(np.median(e1[m])) if m.sum() > 8 else np.nan)
        med_r2s = np.array(med_r2s); med_e1 = np.array(med_e1)
        prof[L] = dict(r=(edges[:-1] + 0.5).tolist(),
                       r2s=med_r2s.tolist(), e1=med_e1.tolist(), n=cnt)

        core = float(np.median(r2s[dist <= 2.5]))
        ring = float(np.median(r2s[(dist > r + 2) & (dist <= r + 5)]))

        # wall = first radius where R2* has moved >35% of the way from core
        # toward the far-field value (median beyond 12 vox)
        far = float(np.nanmedian(med_r2s[(edges[:-1] + 0.5) > 12]))
        wall = np.nan
        if np.isfinite(far) and abs(far - core) > 0.5:
            frac = (med_r2s - core) / (far - core)
            hit = np.where(np.isfinite(frac) & (frac > 0.35))[0]
            if len(hit):
                wall = float(edges[hit[0]] + 0.5)

        # is the ring band inside or outside that wall?
        if np.isnan(wall):
            verdict = "cannot tell"
        elif r + 5 <= wall:
            verdict = "INSIDE tube"
        elif r + 2 >= wall:
            verdict = "outside (agar)"
        else:
            verdict = "STRADDLES wall"

        rows.append(dict(tube=L, gd=gd, marked_r=r, r2s_core=core, r2s_ring=ring,
                         r2s_far=far, wall=wall, ring_lo=r + 2, ring_hi=r + 5,
                         verdict=verdict))
        print(f"{L:>5} {gd:>6.3f} {r:>9.2f} {core:>9.2f} {ring:>9.2f} "
              f"{wall if np.isfinite(wall) else float('nan'):>8.1f}   {verdict:>18}")

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for ax, row in zip(axes.ravel(), rows):
        L = row["tube"]; p = prof[L]
        ax.plot(p["r"], p["r2s"], "o-", color="#c44", lw=1.8, ms=4)
        ax.axvspan(row["ring_lo"], row["ring_hi"], color="#26c", alpha=0.18,
                   label="reference ring")
        ax.axvline(row["marked_r"], color="0.3", ls=":", lw=1.4, label="marked r")
        if np.isfinite(row["wall"]):
            ax.axvline(row["wall"], color="#080", ls="--", lw=1.6, label="wall")
        ax.set_title(f"{L}  [Gd]={row['gd']} mM   ring: {row['verdict']}",
                     fontsize=10)
        ax.grid(alpha=0.3)
        if L == "A":
            ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("distance from mark centre (vox = mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("median R2*  (Hz)")
    fig.suptitle("Is the reference ring inside the tube or in the agar?",
                 fontsize=13)
    fig.tight_layout()
    f = os.path.join(OUT, "fig_ringcheck.png")
    fig.savefig(f, dpi=140)

    json.dump(dict(rows=rows, profiles=prof),
              open(os.path.join(OUT, "ringcheck.json"), "w"), indent=2)
    print(f"\nwrote ringcheck.json and {os.path.basename(f)}")


if __name__ == "__main__":
    main()
