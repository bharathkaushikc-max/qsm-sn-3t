"""The measured-vs-true curve rebuilt on the wall-marked ROIs, with the
reference-placement uncertainty shown rather than hidden.

The point value is the annulus at wall+2..wall+5 mm, which is the geometrically
correct choice and the one validated on synthetic data. The error bar is the
full range obtained as the reference annulus is swept from wall+1 to wall+8 mm
-- the band that stays clear of neighbouring tubes, which sit 24-27 mm away.

Those bars are SYSTEMATIC, not statistical. They do not shrink with averaging,
and they are the honest uncertainty on any single tube's susceptibility from
this phantom. Plotting them is the whole point: on synthetic data the same
sweep is flat to 1.5%, so everything here beyond that is background field.

Reads: results/gd/ref_sweep.json, chi_walls.json, degrade/summary.mat
Writes: results/degrade/fig_curve_walls.png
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

GD = os.path.join(PROJECT_ROOT, "results", "gd")
DEG = os.path.join(PROJECT_ROOT, "results", "degrade")
TRUE_1MM, TRUE_2MM = 0.09035655, 0.08387411
CLEAN_MAX = 8          # gaps beyond this reach neighbouring tubes

COND = [("x1mm_clean", "3 T, 1 mm (noiseless)", TRUE_1MM, "o", "#123f8c"),
        ("x1mm_7T", "7 T, 1 mm", TRUE_1MM, "s", "#2f6fd0"),
        ("x1mm_3T_matched", "3 T, 1 mm (SNR-matched)", TRUE_1MM, "D", "#79a8f0"),
        ("x2mm_clean", "3 T, 2 mm (noiseless)", TRUE_2MM, "o", "#8c4a12"),
        ("x2mm_7T", "7 T, 2 mm", TRUE_2MM, "s", "#d0802f")]

sw = json.load(open(os.path.join(GD, "ref_sweep.json")))
gaps = np.array(sw["gaps"])
keep = gaps <= CLEAN_MAX
i2 = int(np.argmin(np.abs(gaps - 2.0)))

tub = []
for L in "ABCDEF":
    t = sw["tubes"][L]
    s = np.array(t["series"]["wall core"], dtype=float)
    band = s[keep]
    band = band[np.isfinite(band)]
    tub.append(dict(tube=L, gd=t["gd"], true=t["true"], val=float(s[i2]),
                    lo=float(band.min()), hi=float(band.max())))

ST = sio.loadmat(os.path.join(DEG, "summary.mat"), squeeze_me=True,
                 struct_as_record=False)["ST"]
dig = []
for key, name, tr, mk, col in COND:
    st = getattr(ST, key)
    dig.append(dict(name=name, true=tr, mk=mk, col=col,
                    meas=tr + float(np.atleast_1d(st.mb)[0]) / 1e3,
                    err=float(np.atleast_1d(st.sd)[0]) / 1e3))

print(f"{'tube':>5} {'true':>8} {'chi @wall+2':>12} {'range over wall+1..+8':>24}")
print("-" * 54)
for t in tub:
    print(f"{t['tube']:>5} {t['true']:>8.4f} {t['val']:>12.4f} "
          f"{f'{t[chr(108)+chr(111)]:+.3f} .. {t[chr(104)+chr(105)]:+.3f}':>24}")

fig, ax = plt.subplots(figsize=(10.6, 8.4))
lim = 1.15
ax.plot([-0.05, lim], [-0.05, lim], "k--", lw=1.4, zorder=3,
        label="IDEAL — measured = true (fixed, not fitted)")
ax.axvspan(TRUE_2MM, TRUE_1MM, color="#26c", alpha=0.14, zorder=1)

for d in dig:
    ax.errorbar(d["true"], d["meas"], yerr=d["err"] or None, fmt=d["mk"],
                ms=10, color=d["col"], mec="white", mew=1.1, capsize=4,
                zorder=6, label=d["name"])

x = np.array([t["true"] for t in tub])
y = np.array([t["val"] for t in tub])
lo = np.array([t["lo"] for t in tub]); hi = np.array([t["hi"] for t in tub])
ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=14, color="#c44",
            mec="white", mew=1.5, ecolor="#c44", elinewidth=2, capsize=6,
            zorder=7, label="Gd tubes (bar = reference placement)")
for t in tub:
    ax.annotate(t["tube"], (t["true"], t["val"]), textcoords="offset points",
                xytext=(13, -5), fontsize=12, fontweight="bold", color="#c44")

co = np.polyfit(x, y, 1)
xs = np.linspace(-0.02, 0.38, 50)
ax.plot(xs, np.polyval(co, xs), "-", color="#c44", lw=1.6, alpha=0.55,
        zorder=4, label=f"FIT to the Gd tubes — slope {co[0]:.2f}, "
                        f"intercept {co[1]:+.3f}")
r2 = 1 - ((y - np.polyval(co, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
print(f"\nfit through all six: slope {co[0]:.3f} (perfect = 1.000), "
      f"intercept {co[1]:+.4f}, r2 {r2:.3f}")

ax.annotate("substantia nigra\n0.084–0.090 ppm", (0.090, 0.02),
            xytext=(0.135, 0.42), fontsize=10, color="#26c", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#26c", lw=1.1))
ax.set_xlabel("TRUE susceptibility  (ppm)", fontsize=12.5)
ax.set_ylabel("MEASURED susceptibility  (ppm)", fontsize=12.5)
ax.set_xlim(-0.02, 0.38); ax.set_ylim(-0.45, lim)
ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=9)

fig.tight_layout()
p = os.path.join(DEG, "fig_curve_walls.png")
fig.savefig(p, dpi=145)
print(f"wrote {p}")
