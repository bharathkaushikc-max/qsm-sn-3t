"""How much of the chi result is the ROI PLACEMENT?

The question this answers: if the regions were marked again by hand, would the
numbers move, and would they move enough to change the conclusion?

Re-marking once and keeping whichever version looks better is selecting on
outcome. The defensible version is to simulate re-marking many times: jitter
each marked centre by a few voxels and vary the radius over the range the
student's own marks actually spanned (3.07 - 6.00 mm), then recompute chi.

Each REALISATION jitters all six tubes together and recomputes the whole
result -- slope, noise floor, whether tube D clears it -- so the output is a
distribution over plausible hand-markings, not a per-tube error bar.

Reads: results/gd/mid86.npz, tube_cylfit.json
Writes: results/gd/chi_jitter.json
"""
import json
import os

import numpy as np

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "gd")
GAMMA, B0 = 42.577e6, 2.8941
CHI_SLOPE = 0.34

N_REAL = 400           # re-marking realisations
JITTER = 3.0           # centre offset, voxels (= mm); a hand re-mark moves ~this much
R_LO, R_HI = 3.0, 6.0  # radius range spanned by the actual marks
SAFE_R = 6.0           # ROI must stay this far inside the tube axis (wall ~7 mm)

# the marks as made: (d0,d1,d2), r, [Gd], theta
REG = {
    "A": ((55.83, 105.33, 56.0), 4.12, 0.0,   64.0),
    "B": ((91.50,  95.67, 56.0), 6.00, 0.05,  64.0),
    "C": ((108.17, 117.00, 56.0), 3.07, 0.125, 68.0),
    "D": ((67.17,  80.00, 20.0), 4.67, 0.25,  44.0),
    "E": ((86.83,  99.67, 20.0), 4.85, 0.5,   40.0),
    "F": ((105.83, 115.00, 20.0), 4.45, 1.0,   44.0),
}


def field_map():
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, phs_raw, tes = d["mag"], d["phs"], d["tes_ms"]
    phs = phs_raw.astype(np.float32) / 4096.0 * np.pi
    uph = np.unwrap(phs, axis=-1)
    te_s = tes * 1e-3
    k = 1.0 / (2 * np.pi * GAMMA * B0 * 1e-6)

    def fit(idx):
        y = uph[..., idx]
        w = mag[..., idx].astype(np.float64) ** 2
        t = te_s[idx] - te_s[idx].mean()
        Sw = w.sum(-1); Swx = (w * t).sum(-1); Swy = (w * y).sum(-1)
        Swxx = (w * t * t).sum(-1); Swxy = (w * t * y).sum(-1)
        den = Sw * Swxx - Swx ** 2
        s = np.where(np.abs(den) > 1e-12,
                     (Sw * Swxy - Swx * Swy) / np.where(den == 0, 1, den), 0)
        return s * k

    f = 0.5 * (fit(np.arange(0, 8, 2)) + fit(np.arange(1, 8, 2)))
    e1 = mag[:, :, :, 0]
    return f, e1 > np.percentile(e1, 60), mag.shape[:3]


def slope_r2(g, v):
    A = np.vstack([np.ones_like(g), g]).T
    co, *_ = np.linalg.lstsq(A, v, rcond=None)
    ss = ((v - v.mean()) ** 2).sum()
    return co[1], co[0], 1 - ((v - A @ co) ** 2).sum() / max(ss, 1e-12)


def main():
    f, body, N = field_map()
    cyl = {r["tube"]: r for r in json.load(open(os.path.join(OUT, "tube_cylfit.json")))}
    ii, jj, kk = np.indices(N)
    rng = np.random.default_rng(20260806)

    # how far off the fitted tube axis did each mark land?
    print("mark vs fitted tube axis:")
    off = {}
    for L, (c, r, gd, th) in REG.items():
        u = np.array(cyl[L]["axis"]); p = np.array(cyl[L]["centre"])
        dv = np.array(c) - p
        perp = np.linalg.norm(dv - (dv @ u) * u)
        off[L] = perp
        print(f"  {L}: mark {perp:5.2f} vox off axis, marked r {r:.2f} "
              f"-> outer reach {perp + r:5.2f}")
    print()

    tubes = list(REG)
    gd = np.array([REG[L][2] for L in tubes])
    chi_base, per_tube = {}, {L: [] for L in tubes}
    real = []          # per-realisation chi vectors

    for n in range(N_REAL + 1):
        vals, ok = [], True
        for L in tubes:
            c0, r0, g, th = REG[L]
            gfac = (3 * np.cos(np.radians(th)) ** 2 - 1) / 6
            if n == 0:                       # realisation 0 = the marks as made
                c, r = np.array(c0), r0
            else:
                d = rng.normal(size=3)
                d = d / np.linalg.norm(d) * (JITTER * rng.random() ** (1 / 3))
                c = np.array(c0) + d
                r = rng.uniform(R_LO, R_HI)

            dist = np.sqrt((ii - c[0]) ** 2 + (jj - c[1]) ** 2 + (kk - c[2]) ** 2)
            roi = (dist <= r) & body
            ring = (dist > r + 2) & (dist <= r + 5) & body
            if roi.sum() < 20 or ring.sum() < 50:
                ok = False; break
            vals.append((np.median(f[roi]) - np.median(f[ring])) / gfac)

        if not ok:
            continue
        vals = np.array(vals)
        if n == 0:
            chi_base = dict(zip(tubes, vals))
        else:
            real.append(vals)
            for L, v in zip(tubes, vals):
                per_tube[L].append(v)

    real = np.array(real)
    print(f"{len(real)} valid realisations of {N_REAL} "
          f"(jitter {JITTER} vox, radius {R_LO}-{R_HI} mm)\n")

    print(f"{'tube':>5} {'[Gd]':>6} {'true':>8} {'as marked':>10} "
          f"{'jitter med':>11} {'jitter SD':>10} {'p5':>8} {'p95':>8}")
    print("-" * 74)
    for L in tubes:
        v = np.array(per_tube[L])
        print(f"{L:>5} {REG[L][2]:>6.3f} {CHI_SLOPE*REG[L][2]:>8.4f} "
              f"{chi_base[L]:>10.4f} {np.median(v):>11.4f} {v.std():>10.4f} "
              f"{np.percentile(v,5):>8.4f} {np.percentile(v,95):>8.4f}")

    # per realisation: does the CONCLUSION change?
    m = gd >= 0.25
    null = CHI_SLOPE * gd < 0.05          # A, B, C -- true chi below 0.05 ppm
    slopes = np.array([slope_r2(gd[m], r[m])[0] for r in real])
    r2s = np.array([slope_r2(gd[m], r[m])[2] for r in real])
    floors = np.array([r[null].std() for r in real])
    d_idx = tubes.index("D")
    d_vals = real[:, d_idx]
    d_clears = np.abs(d_vals) > floors
    d_right_sign = d_vals > 0

    b_slope, _, b_r2 = slope_r2(gd[m], np.array([chi_base[L] for L in tubes])[m])
    b_floor = np.array([chi_base[L] for L in tubes])[null].std()

    print(f"\nD/E/F slope     as marked {b_slope:+.4f} ppm/mM "
          f"({b_slope/CHI_SLOPE:.2f}x)")
    print(f"                jittered  {np.median(slopes):+.4f} "
          f"[p5 {np.percentile(slopes,5):+.4f}, p95 {np.percentile(slopes,95):+.4f}] "
          f"= {np.percentile(slopes,5)/CHI_SLOPE:.2f}-{np.percentile(slopes,95)/CHI_SLOPE:.2f}x")
    print(f"                r2 median {np.median(r2s):.3f} "
          f"[p5 {np.percentile(r2s,5):.3f}]")
    print(f"\nnoise floor     as marked {b_floor:.4f} ppm")
    print(f"                jittered  {np.median(floors):.4f} "
          f"[p5 {np.percentile(floors,5):.4f}, p95 {np.percentile(floors,95):.4f}]")
    print(f"\ntube D (true +0.0850, the SN-matched one):")
    print(f"  clears its own noise floor in {100*d_clears.mean():.1f}% of re-markings")
    print(f"  comes out POSITIVE in         {100*d_right_sign.mean():.1f}% of re-markings")
    print(f"  within 2x of true (+0.04..+0.17) in "
          f"{100*((d_vals>0.0425)&(d_vals<0.17)).mean():.1f}%")

    # could any re-marking rescue the 3x?
    frac_1x = ((slopes > 0.27) & (slopes < 0.41)).mean()
    print(f"\nfraction of re-markings giving slope within +-20% of 0.34: "
          f"{100*frac_1x:.1f}%")

    json.dump(dict(
        n_real=int(len(real)), jitter_vox=JITTER, r_range=[R_LO, R_HI],
        as_marked={L: float(chi_base[L]) for L in tubes},
        per_tube={L: dict(median=float(np.median(per_tube[L])),
                          sd=float(np.std(per_tube[L])),
                          p5=float(np.percentile(per_tube[L], 5)),
                          p95=float(np.percentile(per_tube[L], 95)))
                  for L in tubes},
        slope=dict(as_marked=float(b_slope), median=float(np.median(slopes)),
                   p5=float(np.percentile(slopes, 5)),
                   p95=float(np.percentile(slopes, 95))),
        floor=dict(as_marked=float(b_floor), median=float(np.median(floors)),
                   p5=float(np.percentile(floors, 5)),
                   p95=float(np.percentile(floors, 95))),
        tube_D=dict(clears_floor_pct=float(100 * d_clears.mean()),
                    positive_pct=float(100 * d_right_sign.mean())),
    ), open(os.path.join(OUT, "chi_jitter.json"), "w"), indent=2)
    print("\nwrote chi_jitter.json")


if __name__ == "__main__":
    main()
