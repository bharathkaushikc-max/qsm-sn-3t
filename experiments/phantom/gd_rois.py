"""Stage 1 triage, step 3: grow proper tube masks from the manual seeds, then
verify the tube LABELS non-circularly using R2*.

The seeds locate the tubes; they do not describe them. Each seed is grown into a
full 3D mask by region growing on the echo-1 magnitude, after which geometry
(axis, angle to B0, volume) and R2* are measured from the image, not assumed.

THE IDENTITY CHECK. Tube labels come from the build order, which is recorded but
was never photographed. R2* is an independent witness: it rises with [Gd] and is
computed from magnitude decay alone -- no phase, no unwrapping, no inversion --
so using it to confirm labels does not contaminate the chi calibration that
follows. Expected slope ~5 Hz/mM, i.e. F should exceed A by ~5 Hz.
"""
import json
import os

import numpy as np
from scipy import ndimage

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "gd")
GD = dict(A=0.0, B=0.05, C=0.125, D=0.25, E=0.5, F=1.0)


def grow(e1, seed, agar, hi):
    """Region-grow a tube from a seed voxel; tubes are brighter than agar."""
    thr = 0.5 * (agar + hi)
    binm = e1 > thr
    lab, _ = ndimage.label(binm)
    s = tuple(int(round(v)) for v in seed)
    l = lab[s]
    if l == 0:  # seed landed on a dim voxel: search a small neighbourhood
        z = 3
        sub = lab[s[0]-z:s[0]+z+1, s[1]-z:s[1]+z+1, s[2]-z:s[2]+z+1]
        vals = sub[sub > 0]
        if vals.size == 0:
            return None
        l = np.bincount(vals).argmax()
    return lab == l


def main():
    # utf-8-sig: PowerShell's Set-Content -Encoding utf8 writes a BOM
    with open(os.path.join(OUT, "tube_marks.json"), encoding="utf-8-sig") as fh:
        marks = json.load(fh)["marks"]
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, tes, bw = d["mag"], d["tes_ms"], d["bw_hz_px"]
    e1 = mag[:, :, :, 0].astype(np.float32)

    noise = np.percentile(e1, 5)
    cont = ndimage.binary_fill_holes(e1 > (noise + 0.25*(np.percentile(e1, 99)-noise)))
    agar = float(np.median(e1[cont]))
    hi = float(np.percentile(e1[cont], 97))

    # per-echo sigma from an air corner; weights need 1/sigma^2, and sigma is NOT
    # constant here because the receive bandwidth ramps 219->357 Hz/px
    sig = np.array([mag[:12, :12, :12, e].std() for e in range(mag.shape[3])])

    rows = []
    masks = {}
    for L in "ABCDEF":
        if L not in marks:
            print(f"  {L}: not marked, skipped"); continue
        m = marks[L]
        seed = (m["d0"], m["d1"], m["d2"])
        msk = grow(e1, seed, agar, hi)
        if msk is None or msk.sum() < 200:
            print(f"  {L}: region growing failed from seed {seed}"); continue
        masks[L] = msk

        idx = np.array(np.nonzero(msk)).T.astype(float)
        cen = idx.mean(0)
        w, v = np.linalg.eigh(np.cov((idx - cen).T))
        axis = v[:, np.argmax(w)]
        proj = (idx - cen) @ axis
        perp = idx - cen - np.outer(proj, axis)
        rad = np.percentile(np.sqrt((perp**2).sum(1)), 95)
        cos_t = abs(axis[0])                      # B0 is along dim0
        theta = np.degrees(np.arccos(np.clip(cos_t, 0, 1)))

        # ---- R2*, BW-weighted, on the tube core only ----------------------
        core = msk & (ndimage.distance_transform_edt(msk) > 3.0)
        if core.sum() < 100:
            core = msk
        S = np.stack([mag[:, :, :, e][core] for e in range(mag.shape[3])], 1)
        ok = S.min(1) > 5*sig[0]
        S = S[ok]
        y = np.log(S)
        wgt = (S**2) / (sig**2)[None, :]          # |S|^2/sigma^2, sigma ~ sqrt(BW)
        t = tes[None, :]
        Sw = wgt.sum(1); Swx = (wgt*t).sum(1); Swy = (wgt*y).sum(1)
        Swxx = (wgt*t*t).sum(1); Swxy = (wgt*t*y).sum(1)
        den = Sw*Swxx - Swx**2
        slope = np.where(np.abs(den) > 1e-12, (Sw*Swxy - Swx*Swy)/np.maximum(den, 1e-12), 0)
        r2s = -slope * 1000.0                      # ms^-1 -> s^-1

        rows.append(dict(tube=L, gd=GD[L], nvox=int(msk.sum()),
                         vol_ml=msk.sum()/1000.0, cen=cen.tolist(),
                         theta=float(theta), radius=float(rad),
                         length=float(proj.max()-proj.min()),
                         internal=float((3*cos_t**2-1)/6),
                         r2s=float(np.median(r2s)), r2s_n=int(ok.sum())))

    print(f"\n{'tube':>4} {'[Gd]':>6} {'vol mL':>7} {'radius':>7} {'length':>7} "
          f"{'theta B0':>9} {'(3c2-1)/6':>10} {'R2* Hz':>8} {'core vox':>9}")
    print("-"*80)
    for r in rows:
        print(f"{r['tube']:>4} {r['gd']:>6.3f} {r['vol_ml']:>7.2f} {r['radius']:>7.1f} "
              f"{r['length']:>7.1f} {r['theta']:>8.1f}d {r['internal']:>10.4f} "
              f"{r['r2s']:>8.2f} {r['r2s_n']:>9d}")

    # ---- the identity check -------------------------------------------------
    g = np.array([r["gd"] for r in rows]); q = np.array([r["r2s"] for r in rows])
    if len(g) >= 3:
        A = np.vstack([np.ones_like(g), g]).T
        coef, *_ = np.linalg.lstsq(A, q, rcond=None)
        pred = A @ coef
        ss = 1 - ((q-pred)**2).sum()/max(((q-q.mean())**2).sum(), 1e-12)
        print(f"\nR2* vs [Gd]:  slope {coef[1]:.2f} Hz/mM   intercept {coef[0]:.2f} Hz   r2 {ss:.3f}")
        print(f"  literature expectation ~5 Hz/mM (Rohrer 2005 plasma 5.2, Sasaki 2005 water 5.09)")
        order_ok = np.all(np.diff(q[np.argsort(g)]) > -0.5)
        print(f"  R2* increases with nominal [Gd]?  {'YES' if order_ok else 'NO - LABELS SUSPECT'}")
        print(f"  fill volumes vs 17 mL: " +
              ", ".join(f"{r['tube']} {r['vol_ml']:.1f}" for r in rows))

    json.dump(rows, open(os.path.join(OUT, "tube_geometry.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(OUT, "tube_masks.npz"),
                        **{L: masks[L] for L in masks})
    print(f"\nwrote tube_geometry.json, tube_masks.npz")


if __name__ == "__main__":
    main()
