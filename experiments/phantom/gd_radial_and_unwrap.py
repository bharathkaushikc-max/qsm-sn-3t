"""Two diagnostics.

TEST 1 - RADIAL R2*. If the 15.77 Hz/mM slope is inflated by dephasing from the
tube/agar susceptibility mismatch, the effect must be strongest where the field
gradient is largest, i.e. near the wall, and weakest on the axis. R2* against
radial distance therefore either confirms the mechanism or kills it.

TEST 2 - UNWRAPPING ERRORS. The real field map keeps 188.7 ppb of residual after
polynomial background removal, where synthetic data reduces to 5.5. One arithmetic
fact makes that suspicious: a SINGLE 2*pi temporal-unwrapping error, over the
odd-echo TE span of 30 ms, displaces the fitted field by

    1 / (gamma * B0 * TE_span) = 1 / (42.577e6 * 2.8941 * 0.030) = 0.27 ppm

i.e. 270 ppb -- the same order as the residual. If the field histogram shows
discrete satellite lobes near multiples of 270 ppb, the residual is unwrapping
failures rather than genuine background, and it is fixable.
"""
import json
import os

import numpy as np

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "gd")
LET = "ABCDEF"
GAMMA, B0 = 42.577e6, 2.8941
PPM_PER_RAD_S = 1.0 / (2 * np.pi * GAMMA * B0 * 1e-6)


def main():
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, phs_raw, tes = d["mag"], d["phs"], d["tes_ms"]
    sig = np.array([mag[:12, :12, :12, e].std() for e in range(mag.shape[3])])
    cyl = {r["tube"]: r for r in json.load(open(os.path.join(OUT, "tube_cylfit.json")))}
    N = mag.shape[:3]
    ii, jj, kk = np.indices(N)

    # ---------------- TEST 1: radial R2* --------------------------------
    print("TEST 1 - R2* vs radial distance from the tube axis")
    print("  expect: RISING toward the wall if susceptibility-gradient dephasing")
    print("          is inflating the slope; FLAT if it is not.\n")
    bands = [(0, 2), (2, 3.5), (3.5, 5), (5, 6.5)]
    print(f"  {'tube':>4} {'[Gd]':>6} " + " ".join(f"{f'{a}-{b}mm':>9}" for a, b in bands))
    print("  " + "-" * 56)
    tab = {}
    for L in LET:
        c = np.array(cyl[L]["centre"]); u = np.array(cyl[L]["axis"])
        half = cyl[L]["half_len_mm"]
        dv = np.stack([ii - c[0], jj - c[1], kk - c[2]], -1)
        t = dv @ u
        perp = np.sqrt(np.maximum((dv**2).sum(-1) - t**2, 0))
        row = []
        for a, b in bands:
            m = (perp >= a) & (perp < b) & (np.abs(t) <= half)
            if m.sum() < 100:
                row.append(np.nan); continue
            S = np.stack([mag[:, :, :, e][m] for e in range(8)], 1).astype(float)
            S = S[S.min(1) > 5 * sig[0]]
            if S.shape[0] < 50:
                row.append(np.nan); continue
            y = np.log(S); w = S**2 / (sig**2)[None, :]; tt = tes[None, :]
            Sw, Swx, Swy = w.sum(1), (w*tt).sum(1), (w*y).sum(1)
            Swxx, Swxy = (w*tt*tt).sum(1), (w*tt*y).sum(1)
            den = Sw*Swxx - Swx**2
            r2s = -np.where(np.abs(den) > 1e-12,
                            (Sw*Swxy - Swx*Swy)/np.where(den == 0, 1, den), 0)*1000
            row.append(float(np.median(r2s)))
        tab[L] = row
        print(f"  {L:>4} {cyl[L]['gd']:>6.3f} " + " ".join(f"{v:>9.2f}" for v in row))

    # slope per band: does the CALIBRATION slope change with radius?
    gd = np.array([cyl[L]["gd"] for L in LET])
    print(f"\n  {'band':>10} {'slope Hz/mM':>13} {'vs literature 5.09':>20}")
    for bi, (a, b) in enumerate(bands):
        v = np.array([tab[L][bi] for L in LET])
        ok = np.isfinite(v)
        if ok.sum() < 4:
            continue
        A = np.vstack([np.ones(ok.sum()), gd[ok]]).T
        co, *_ = np.linalg.lstsq(A, v[ok], rcond=None)
        print(f"  {f'{a}-{b} mm':>10} {co[1]:>13.2f} {co[1]/5.09:>19.2f}x")
    print("\n  READ: if the slope RISES with radius, gradient dephasing is real and")
    print("  the literature comparison (spin-echo r2) is the wrong one. If it is")
    print("  FLAT, the 3.1x has another cause.")

    # ---------------- TEST 2: unwrapping errors -------------------------
    print("\n\nTEST 2 - is the field residual made of 2*pi unwrapping errors?")
    phs = phs_raw.astype(np.float32) / 4096.0 * np.pi
    uph = np.unwrap(phs, axis=-1)
    odd, even = np.arange(0, 8, 2), np.arange(1, 8, 2)

    def fit(idx):
        y = uph[..., idx]; w = mag[..., idx].astype(float)**2
        t = tes[idx]; t = t - t.mean()
        Sw = w.sum(-1); Swy = (w*y).sum(-1)
        Swx = (w*t).sum(-1); Swxx = (w*t*t).sum(-1); Swxy = (w*t*y).sum(-1)
        den = Sw*Swxx - Swx**2
        s = np.where(np.abs(den) > 1e-12, (Sw*Swxy - Swx*Swy)/np.where(den == 0, 1, den), 0)
        return s * 1e3 * PPM_PER_RAD_S       # ppb

    f = 0.5*(fit(odd) + fit(even))
    e1 = mag[:, :, :, 0]
    body = e1 > np.percentile(e1, 60)
    v = f[body]
    span = tes[odd].max() - tes[odd].min()
    step = 1e3 / (GAMMA * B0 * span * 1e-3) * 1e-6 * 1e6   # ppb per 2pi
    step = 1.0 / (GAMMA * B0 * (span*1e-3)) * 1e9
    print(f"  one 2*pi error over the {span:.0f} ms odd-echo span = {step:.0f} ppb")
    print(f"  field inside phantom: std {v.std():.1f} ppb, IQR {np.subtract(*np.percentile(v,[75,25])):.1f} ppb")
    print(f"  range {v.min():.0f} .. {v.max():.0f} ppb")
    hist, edges = np.histogram(v, bins=60, range=(np.percentile(v, 0.2), np.percentile(v, 99.8)))
    print(f"\n  histogram (peaks separated by ~{step:.0f} ppb would mean unwrap errors):")
    mx = hist.max()
    for h, lo in zip(hist, edges[:-1]):
        if h > mx*0.02:
            print(f"   {lo:+8.0f} ppb | {'#'*int(60*h/mx)} {h}")


if __name__ == "__main__":
    main()
