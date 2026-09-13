"""Measure each tube's axis DIRECTLY from the data, and with it the angle to B0.

Why this matters: chi = delta_field / gfac with gfac = (3cos^2(theta)-1)/6, so an
error in theta scales chi directly. The angles used so far came from
tube_cylfit.json, whose axes are now known to be unreliable -- it extrapolates
its fitted cores 20+ mm to reach the marks, and its axis for tube F disagrees
with a direct measurement by 6 degrees.

Direct measurement instead: select voxels near each mark whose R2* separates
them from agar (agar sits at 2.9 Hz), then take the principal axis by SVD. This
uses no cylinder fit and no assumed geometry.

Tubes that separate cleanly: A (0.4 Hz, distilled water -- BELOW agar), E (8.2),
F (16.8). B (1.4), C (3.4) and D (4.7) sit in the agar peak, so for those the
axis is inherited from the layer-mate that did separate -- the tubes lie flat,
3 per layer, so within a layer they are parallel. The script reports how well
the layer-mates agree, which is the check on that assumption.

B0 is along +d0 ([1,0,0]) for this coronal slab.

Reads: results/gd/mid86.npz
Writes: results/gd/tube_axes.json
"""
import json
import os

import numpy as np

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "gd")
B0_DIR = np.array([1.0, 0.0, 0.0])

# mark centre, [Gd], assumed theta (from the old cylinder fit), R2* band, layer
REG = {
    "A": ((55.83, 105.33, 56.0), 0.0,   64.0, (-5.0, 1.2), 1),
    "B": ((91.50,  95.67, 56.0), 0.05,  64.0, (0.8, 1.9),   1),
    "C": ((108.17, 117.00, 56.0), 0.125, 68.0, (3.0, 4.2),  1),
    "D": ((67.17,  80.00, 20.0), 0.25,  44.0, (3.9, 5.6),   2),
    "E": ((86.83,  99.67, 20.0), 0.5,   40.0, (6.0, 11.0),  2),
    "F": ((105.83, 115.00, 20.0), 1.0,   44.0, (11.0, 60.0), 2),
}
CLEAN = {"A", "E", "F"}          # separable from agar without ambiguity


def r2s_map(mag, tes):
    lg = np.log(np.maximum(mag, 1e-6))
    t = tes - tes.mean(); w = mag ** 2
    Sw = w.sum(-1); Swx = (w * t).sum(-1); Swy = (w * lg).sum(-1)
    Swxx = (w * t * t).sum(-1); Swxy = (w * lg * t).sum(-1)
    den = Sw * Swxx - Swx ** 2
    return -1e3 * np.where(np.abs(den) > 1e-12,
                           (Sw * Swxy - Swx * Swy) / np.where(den == 0, 1, den), 0)


def gfac(theta_deg):
    return (3 * np.cos(np.radians(theta_deg)) ** 2 - 1) / 6


def main():
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, tes = d["mag"].astype(np.float64), d["tes_ms"]
    r2s = r2s_map(mag, tes)
    e1 = mag[..., 0]
    body = e1 > np.percentile(e1, 60)
    ii, jj, kk = np.indices(mag.shape[:3])

    meas = {}
    print(f"{'tube':>5} {'sep':>5} {'n vox':>7} {'axis (d0,d1,d2)':>26} "
          f"{'theta':>7} {'assumed':>8} {'d theta':>8} {'off axis':>9}")
    print("-" * 84)

    for L, (c, gd, th_old, band, layer) in REG.items():
        dist = np.sqrt((ii - c[0]) ** 2 + (jj - c[1]) ** 2 + (kk - c[2]) ** 2)
        sel = (dist < 22) & body & (r2s > band[0]) & (r2s < band[1])
        if sel.sum() < 800:
            print(f"{L:>5}  too few voxels ({sel.sum()})"); continue
        pts = np.stack(np.where(sel), -1).astype(float)
        ctr = pts.mean(0); X = pts - ctr
        u = np.linalg.svd(X, full_matrices=False)[2][0]
        if u @ B0_DIR < 0:
            u = -u
        th = float(np.degrees(np.arccos(abs(u @ B0_DIR))))
        dv = np.array(c) - ctr
        off = float(np.linalg.norm(dv - (dv @ u) * u))
        meas[L] = dict(axis=u.tolist(), theta=th, n=int(sel.sum()),
                       off=off, layer=layer, clean=L in CLEAN)
        print(f"{L:>5} {'YES' if L in CLEAN else '  ~':>5} {sel.sum():>7d} "
              f"[{u[0]:+.3f} {u[1]:+.3f} {u[2]:+.3f}] {th:>7.1f} {th_old:>8.1f} "
              f"{th - th_old:>+8.1f} {off:>9.2f}")

    # do the layer-mates agree? that is the test of the parallel assumption
    print()
    for layer in (1, 2):
        mem = [L for L in meas if meas[L]["layer"] == layer]
        cl = [L for L in mem if meas[L]["clean"]]
        if len(mem) < 2:
            continue
        us = np.array([meas[L]["axis"] for L in mem])
        pair = max(abs(np.degrees(np.arccos(np.clip(
            us[a] @ us[b], -1, 1)))) for a in range(len(mem))
            for b in range(a + 1, len(mem)))
        print(f"layer {layer} ({''.join(mem)}): max pairwise axis disagreement "
              f"{pair:.1f} deg   clean members: {''.join(cl) or 'none'}")

    print(f"\n{'tube':>5} {'theta old':>10} {'theta new':>10} "
          f"{'gfac old':>10} {'gfac new':>10} {'chi scales by':>14}")
    print("-" * 66)
    out = []
    for L, (c, gd, th_old, band, layer) in REG.items():
        if L not in meas:
            continue
        th_new = meas[L]["theta"]
        go, gn = gfac(th_old), gfac(th_new)
        print(f"{L:>5} {th_old:>10.1f} {th_new:>10.1f} {go:>10.4f} {gn:>10.4f} "
              f"{go/gn:>13.3f}x")
        out.append(dict(tube=L, gd=gd, layer=layer, clean=L in CLEAN,
                        theta_old=th_old, theta_new=th_new,
                        gfac_old=float(go), gfac_new=float(gn),
                        axis=meas[L]["axis"], mark_off_axis=meas[L]["off"],
                        n_vox=meas[L]["n"]))

    json.dump(out, open(os.path.join(OUT, "tube_axes.json"), "w"), indent=2)
    print("\nwrote tube_axes.json")


if __name__ == "__main__":
    main()
