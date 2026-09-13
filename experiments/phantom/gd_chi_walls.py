"""Chi from wall-referenced ROIs: the reference annulus is now provably in agar.

The defect this fixes (gd_ringcheck.py): the old reference ring at r+2..r+5 from
a small centre patch landed INSIDE the tube for C and F and straddled the wall
for A, B and E. The internal-field relation needs the reference outside the
cylinder, so that ring was partly differencing the tube against itself.

With the wall marked on each tube's own perpendicular cross-section
(gd_make_gui3.py) the geometry is explicit:
    core     perpendicular radius < CORE_FRAC * R      (clear of partial volume)
    annulus  perpendicular radius R+2 .. R+5           (agar, verified below)
both truncated to +/-LEN/2 along the tube axis.

Two things make the annulus the right reference rather than just a safer ring:
it is COMPLETE in the perpendicular plane, and the external field of a
susceptibility cylinder varies as cos(2*phi) about its axis -- so its azimuthal
average is zero. A full annulus therefore recovers the local background without
having to retreat far enough for the perturbation to decay, which is what would
otherwise drag the reference out to where background drift takes over. The mean
is what carries that cancellation, so the annulus uses a mean; the core uses a
median, being robust and uniform anyway.

All six tubes are physically identical, so a common radius (the mean of the six
marks) is also reported -- it averages down marking noise at the cost of
assuming the marks share one truth.

Reads: results/gd/mid86.npz, marks_walls.json, tube_axes.json
Writes: results/gd/chi_walls.json
"""
import json
import os

import numpy as np

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "gd")
GAMMA, B0, CHI_SLOPE = 42.577e6, 2.8941, 0.34
CORE_FRAC = 0.45
LEN = 16.0
GAP, WIDTH = 2.0, 3.0        # annulus spans R+GAP .. R+GAP+WIDTH


def field_and_r2s(mag, phs_raw, tes):
    phs = phs_raw.astype(np.float32) / 4096.0 * np.pi
    uph = np.unwrap(phs, axis=-1)
    te_s = tes * 1e-3
    k = 1.0 / (2 * np.pi * GAMMA * B0 * 1e-6)
    w_all = mag.astype(np.float64) ** 2

    def wfit(y, idx, t_all):
        w = w_all[..., idx]
        t = t_all[idx] - t_all[idx].mean()
        Sw = w.sum(-1); Swx = (w * t).sum(-1); Swy = (w * y[..., idx]).sum(-1)
        Swxx = (w * t * t).sum(-1); Swxy = (w * t * y[..., idx]).sum(-1)
        den = Sw * Swxx - Swx ** 2
        return np.where(np.abs(den) > 1e-12,
                        (Sw * Swxy - Swx * Swy) / np.where(den == 0, 1, den), 0)

    f = 0.5 * (wfit(uph, np.arange(0, 8, 2), te_s)
               + wfit(uph, np.arange(1, 8, 2), te_s)) * k
    r2s = -1e3 * wfit(np.log(np.maximum(mag, 1e-6)), np.arange(8), tes)
    return f, r2s


def main():
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, phs_raw, tes = d["mag"], d["phs"], d["tes_ms"]
    M = json.load(open(os.path.join(OUT, "marks_walls.json")))["marks"]
    ax = {r["tube"]: r for r in json.load(open(os.path.join(OUT, "tube_axes.json")))}

    f, r2s = field_and_r2s(mag, phs_raw, tes)
    e1 = mag[..., 0]
    body = e1 > np.percentile(e1, 60)
    ii, jj, kk = np.indices(e1.shape)

    Rs = np.array([M[L]["R"] for L in M])
    R_common = float(Rs.mean())
    print(f"wall radii marked: " + "  ".join(f"{L} {M[L]['R']:.2f}" for L in M))
    print(f"mean {R_common:.2f} mm, SD {Rs.std():.2f} mm "
          f"(six identical tubes -> the SD is marking noise)\n")

    # agar reference level, far from every tube
    far = body.copy()
    for L in M:
        c = np.array(M[L]["c0"]) + M[L]["t"] * np.array(M[L]["axis"]) \
            + M[L]["p"] * np.array(M[L]["v"]) + M[L]["q"] * np.array(M[L]["w"])
        far &= np.sqrt((ii - c[0]) ** 2 + (jj - c[1]) ** 2 + (kk - c[2]) ** 2) > 26
    agar_r2s = float(np.median(r2s[far]))
    print(f"agar R2* = {agar_r2s:.2f} Hz\n")

    results = {}
    for mode, radius_of in (("marked R", lambda L: M[L]["R"]),
                            ("common R", lambda L: R_common)):
        rows = []
        print(f"=== {mode} ===")
        print(f"{'tube':>5} {'[Gd]':>6} {'true':>8} {'R':>5} {'n core':>7} "
              f"{'n ann':>7} {'R2* core':>9} {'R2* ann':>8} {'dfield ppb':>11} "
              f"{'chi':>9} {'err':>8}")
        for L in "ABCDEF":
            m = M[L]
            u = np.array(m["axis"]); u /= np.linalg.norm(u)
            c = (np.array(m["c0"]) + m["t"] * u
                 + m["p"] * np.array(m["v"]) + m["q"] * np.array(m["w"]))
            R = radius_of(L)

            dv = np.stack([ii - c[0], jj - c[1], kk - c[2]], -1)
            t = dv @ u
            perp = np.sqrt(np.maximum((dv ** 2).sum(-1) - t ** 2, 0))
            inlen = np.abs(t) <= LEN / 2
            core = (perp <= CORE_FRAC * R) & inlen & body
            ann = (perp >= R + GAP) & (perp <= R + GAP + WIDTH) & inlen & body

            if core.sum() < 20 or ann.sum() < 100:
                print(f"{L:>5}  too few voxels ({core.sum()}, {ann.sum()})")
                continue

            # core: median (uniform field, robust). annulus: MEAN (cos(2phi)
            # cancellation is a mean property, not a median one).
            df = float(np.median(f[core]) - np.mean(f[ann]))
            chi = df / ax[L]["gfac_new"]
            true = CHI_SLOPE * m["gd_mM"]
            err = (chi - true) / true * 100 if true > 0.02 else np.nan
            rc, ra = float(np.median(r2s[core])), float(np.median(r2s[ann]))
            rows.append(dict(tube=L, gd=m["gd_mM"], true=true, R=R,
                             n_core=int(core.sum()), n_ann=int(ann.sum()),
                             r2s_core=rc, r2s_ann=ra, dfield_ppb=1e3 * df, chi=chi))
            es = f"{err:+7.1f}%" if np.isfinite(err) else "      -"
            print(f"{L:>5} {m['gd_mM']:>6.3f} {true:>8.4f} {R:>5.2f} "
                  f"{core.sum():>7d} {ann.sum():>7d} {rc:>9.2f} {ra:>8.2f} "
                  f"{1e3*df:>11.2f} {chi:>9.4f} {es:>8}")

        v = np.array([r["chi"] for r in rows]); g = np.array([r["gd"] for r in rows])
        floor = float(np.std(v[CHI_SLOPE * g < 0.05]))
        out = {}
        for sel, lbl in ((g >= 0.25, "D/E/F"), (g >= 0.5, "E/F  ")):
            if sel.sum() >= 2:
                A = np.vstack([np.ones(sel.sum()), g[sel]]).T
                co, *_ = np.linalg.lstsq(A, v[sel], rcond=None)
                ss = ((v[sel] - v[sel].mean()) ** 2).sum()
                r2 = 1 - ((v[sel] - A @ co) ** 2).sum() / max(ss, 1e-12)
                out[lbl.strip()] = float(co[1])
                print(f"  {lbl} slope {co[1]:+.4f} ppm/mM  r2 {r2:.3f}  "
                      f"({co[1]/CHI_SLOPE:.2f}x)")
        print(f"  noise floor (A/B/C) {floor:.4f} ppm")
        dchi = [r for r in rows if r["tube"] == "D"][0]["chi"]
        print(f"  tube D {dchi:+.4f} ppm (true +0.0850) -> "
              f"{'ABOVE' if abs(dchi) > floor else 'below'} floor, "
              f"sign {'CORRECT' if dchi > 0 else 'wrong'}\n")
        results[mode] = dict(rows=rows, floor=floor, slopes=out)

        agar_ok = all(abs(r["r2s_ann"] - agar_r2s) < abs(r["r2s_core"] - agar_r2s)
                      or r["gd"] < 0.2 for r in rows)
        print(f"  annulus closer to agar R2* than the core is, for every "
              f"Gd-bearing tube: {'YES' if agar_ok else 'NO'}\n")

    json.dump(dict(agar_r2s=agar_r2s, R_common=R_common, core_frac=CORE_FRAC,
                   length_mm=LEN, gap=GAP, width=WIDTH, results=results),
              open(os.path.join(OUT, "chi_walls.json"), "w"), indent=2, default=float)
    print("wrote chi_walls.json")


if __name__ == "__main__":
    main()
