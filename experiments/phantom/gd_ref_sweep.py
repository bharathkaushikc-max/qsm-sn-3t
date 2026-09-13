"""How much does the answer depend on WHERE the reference sits? Real data.

On synthetic data with a known cylinder, every reference distance from the wall
out to 30 mm recovers chi to within 1.5% (gd_ref_scheme_synth.py). The geometry
is therefore not in dispute. Any dependence on reference distance in the REAL
phantom is background contamination, and this measures it.

For each tube, using the wall-marked centre and axis, the reference annulus is
swept outward and chi recomputed. A flat curve means the reference is clean; a
sloped one means the background is being picked up, and the slope is how much.

This also separates the two things that changed at once between the old and new
measurements -- the reference band AND the core centre/size -- by running both
core definitions over the same sweep.

Reads: results/gd/mid86.npz, marks_walls.json, tube_axes.json
Writes: results/gd/ref_sweep.json, fig_ref_sweep.png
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
GAMMA, B0, CHI_SLOPE = 42.577e6, 2.8941, 0.34
LEN, WIDTH = 16.0, 3.0
GAPS = np.arange(1.0, 16.1, 1.0)

OLD = {"A": ((55.83, 105.33, 56.0), 4.12), "B": ((91.50, 95.67, 56.0), 6.00),
       "C": ((108.17, 117.0, 56.0), 3.07), "D": ((67.17, 80.0, 20.0), 4.67),
       "E": ((86.83, 99.67, 20.0), 4.85), "F": ((105.83, 115.0, 20.0), 4.45)}


def main():
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, phs_raw, tes = d["mag"], d["phs"], d["tes_ms"]
    M = json.load(open(os.path.join(OUT, "marks_walls.json")))["marks"]
    ax = {r["tube"]: r for r in json.load(open(os.path.join(OUT, "tube_axes.json")))}

    phs = phs_raw.astype(np.float32) / 4096.0 * np.pi
    uph = np.unwrap(phs, axis=-1)
    te_s = tes * 1e-3
    k = 1.0 / (2 * np.pi * GAMMA * B0 * 1e-6)
    w_all = mag.astype(np.float64) ** 2

    def fit(idx):
        y = uph[..., idx]; w = w_all[..., idx]
        t = te_s[idx] - te_s[idx].mean()
        Sw = w.sum(-1); Swx = (w * t).sum(-1); Swy = (w * y).sum(-1)
        Swxx = (w * t * t).sum(-1); Swxy = (w * t * y).sum(-1)
        den = Sw * Swxx - Swx ** 2
        return np.where(np.abs(den) > 1e-12,
                        (Sw * Swxy - Swx * Swy) / np.where(den == 0, 1, den), 0) * k

    f = 0.5 * (fit(np.arange(0, 8, 2)) + fit(np.arange(1, 8, 2)))
    e1 = mag[..., 0]
    body = e1 > np.percentile(e1, 60)
    ii, jj, kk = np.indices(e1.shape)

    out, fig_rows = {}, []
    for L in "ABCDEF":
        m = M[L]
        u = np.array(m["axis"]); u /= np.linalg.norm(u)
        cw = (np.array(m["c0"]) + m["t"] * u
              + m["p"] * np.array(m["v"]) + m["q"] * np.array(m["w"]))
        R, gf = m["R"], ax[L]["gfac_new"]
        true = CHI_SLOPE * m["gd_mM"]

        series = {}
        for cname, centre, crad in (("wall core", cw, 0.45 * R),
                                    ("old patch", np.array(OLD[L][0]), OLD[L][1])):
            dv = np.stack([ii - centre[0], jj - centre[1], kk - centre[2]], -1)
            t = dv @ u
            perp = np.sqrt(np.maximum((dv ** 2).sum(-1) - t ** 2, 0))
            inlen = np.abs(t) <= LEN / 2
            core = (perp <= crad) & inlen & body
            cval = float(np.median(f[core])) if core.sum() >= 20 else np.nan
            chis = []
            for g in GAPS:
                ann = (perp >= R + g) & (perp <= R + g + WIDTH) & inlen & body
                chis.append((cval - float(np.mean(f[ann]))) / gf
                            if ann.sum() >= 200 else np.nan)
            series[cname] = chis
        out[L] = dict(gd=m["gd_mM"], true=true, R=R, series=series)
        fig_rows.append((L, m["gd_mM"], true, series))

        s = series["wall core"]
        ok = np.isfinite(s)
        print(f"{L} ({m['gd_mM']:.3f} mM, true {true:.4f}): "
              f"chi ranges {np.nanmin(s):+.4f} .. {np.nanmax(s):+.4f} "
              f"over reference gaps {GAPS[0]:.0f}-{GAPS[-1]:.0f} mm "
              f"(spread {np.nanmax(s)-np.nanmin(s):.4f} ppm)")

    fig, axs = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for a, (L, gd, true, series) in zip(axs.ravel(), fig_rows):
        for nm, st, c in (("wall core", "-", "#c44"), ("old patch", "--", "#26c")):
            a.plot(GAPS, series[nm], st, marker="o", ms=3.5, color=c, label=nm)
        a.axhline(true, color="k", ls=":", lw=1.5, label="true")
        a.set_title(f"{L}   {gd} mM   true {true:.3f} ppm", fontsize=10)
        a.grid(alpha=0.3)
        if L == "A":
            a.legend(fontsize=8)
    for a in axs[1]:
        a.set_xlabel("reference annulus gap beyond the wall (mm)")
    for a in axs[:, 0]:
        a.set_ylabel("measured chi (ppm)")
    fig.suptitle("Does the answer depend on where the reference sits?\n"
                 "flat = clean reference; sloped = background contamination "
                 "(synthetic data is flat to 1.5%)", fontsize=12)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_ref_sweep.png")
    fig.savefig(p, dpi=130)
    json.dump(dict(gaps=GAPS.tolist(), tubes=out),
              open(os.path.join(OUT, "ref_sweep.json"), "w"), indent=2, default=float)
    print(f"\nwrote ref_sweep.json and {os.path.basename(p)}")


if __name__ == "__main__":
    main()
