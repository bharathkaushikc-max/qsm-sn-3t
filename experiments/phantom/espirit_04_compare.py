"""Step 4: align the ESPIRiT reconstruction to the DICOM volume, then rerun the
chi measurement on it and compare.

Two things have to be established before any comparison means anything:

ORIENTATION. TWIX comes out in scanner logical axes (Col, Lin, Par); the DICOM
volume was assembled by sorting on ImagePositionPatient. The two can differ by
an axis swap and by flips. Rather than reason about Siemens conventions, this
searches the 16 candidate transforms (2 axis orders that preserve the shape, 8
flip combinations) and picks the one maximising correlation with the DICOM
echo-1 magnitude. That is verifiable rather than assumed.

PHASE SIGN. If the two reconstructions use opposite phase conventions the field
map, and therefore chi, flips sign. Checked explicitly against the DICOM field
map rather than inferred.

Only then is chi recomputed, using the SAME marked ROIs and the SAME measured
tube angles, so the single variable is the coil combination.

Reads: results/gd/mid86_espirit.npz, mid86.npz, tube_axes.json
Writes: results/gd/chi_espirit.json, fig_espirit_vs_dicom.png
"""
import itertools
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

REG = {
    "A": ((55.83, 105.33, 56.0), 4.12, 0.0),
    "B": ((91.50,  95.67, 56.0), 6.00, 0.05),
    "C": ((108.17, 117.00, 56.0), 3.07, 0.125),
    "D": ((67.17,  80.00, 20.0), 4.67, 0.25),
    "E": ((86.83,  99.67, 20.0), 4.85, 0.5),
    "F": ((105.83, 115.00, 20.0), 4.45, 1.0),
}


def field_from_phase(phs_rad, mag, tes_ms):
    """Same recipe as gd_chi_local: temporal unwrap, odd/even split, |S|^2 fit."""
    uph = np.unwrap(phs_rad, axis=-1)
    te_s = tes_ms * 1e-3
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

    return 0.5 * (fit(np.arange(0, 8, 2)) + fit(np.arange(1, 8, 2)))


def best_transform(ref_mag, test_mag):
    """Search axis orders and flips. Scored by Dice overlap of the object
    masks, NOT intensity correlation: ESPIRiT divides out the coil sensitivity
    that the DICOM keeps, so their shading differs by construction and a
    correlation would measure that difference rather than alignment."""
    rm = ref_mag > np.percentile(ref_mag, 60)
    best = None
    for perm in [(0, 1, 2), (1, 0, 2)]:
        t0 = np.transpose(test_mag, perm)
        if t0.shape != ref_mag.shape:
            continue
        for fl in itertools.product([False, True], repeat=3):
            t = t0
            for ax, f in enumerate(fl):
                if f:
                    t = np.flip(t, axis=ax)
            tm = t > np.percentile(t, 60)
            dice = 2 * (rm & tm).sum() / (rm.sum() + tm.sum())
            if best is None or dice > best[2]:
                best = (perm, fl, float(dice), t)
    return best


def chi_table(f, body, ax, label):
    ii, jj, kk = np.indices(f.shape)
    rows = []
    for L, (c, r, gd) in REG.items():
        dist = np.sqrt((ii - c[0]) ** 2 + (jj - c[1]) ** 2 + (kk - c[2]) ** 2)
        roi = (dist <= r) & body
        ring = (dist > r + 2) & (dist <= r + 5) & body
        if roi.sum() < 20 or ring.sum() < 50:
            rows.append(dict(tube=L, gd=gd, chi=np.nan)); continue
        df = float(np.median(f[roi]) - np.median(f[ring]))
        rows.append(dict(tube=L, gd=gd, true=CHI_SLOPE * gd,
                         dfield_ppb=1e3 * df, chi=df / ax[L]["gfac_new"]))
    v = np.array([r["chi"] for r in rows]); g = np.array([r["gd"] for r in rows])
    ok = np.isfinite(v)
    floor = float(np.std(v[ok & (CHI_SLOPE * g < 0.05)]))
    m = ok & (g >= 0.5)
    slope = np.polyfit(g[m], v[m], 1)[0] if m.sum() >= 2 else np.nan
    print(f"\n{label}")
    print(f"  {'tube':>5} {'[Gd]':>6} {'true':>8} {'dfield ppb':>11} {'chi':>9} {'err':>8}")
    for r in rows:
        e = ((r["chi"] - r["true"]) / r["true"] * 100
             if r.get("true", 0) > 0.02 and np.isfinite(r["chi"]) else np.nan)
        es = f"{e:+7.1f}%" if np.isfinite(e) else "      -"
        print(f"  {r['tube']:>5} {r['gd']:>6.3f} {r.get('true',0):>8.4f} "
              f"{r.get('dfield_ppb',np.nan):>11.2f} {r['chi']:>9.4f} {es:>8}")
    print(f"  E/F slope {slope:+.4f} ppm/mM ({slope/CHI_SLOPE:.2f}x)   "
          f"noise floor {floor:.4f} ppm")
    return rows, floor, float(slope)


def main():
    dic = np.load(os.path.join(OUT, "mid86.npz"))
    esp = np.load(os.path.join(OUT, "mid86_espirit.npz"))
    ax = {r["tube"]: r for r in json.load(open(os.path.join(OUT, "tube_axes.json")))}
    tes = dic["tes_ms"]

    dmag = dic["mag"].astype(np.float32)
    dphs = dic["phs"].astype(np.float32) / 4096.0 * np.pi     # DICOM ints -> rad
    emag, ephs = esp["mag"].astype(np.float32), esp["phs"].astype(np.float32)
    # ESPIRiT magnitudes are ~1e-3 where DICOM is ~1e3. The |S|^2 weights and
    # the conditioning guard in the fit are absolute, so rescale to a common
    # scale first. This is a pure gain change: it touches neither phase nor
    # the relative weighting.
    emag *= float(np.percentile(dmag, 99) / np.percentile(emag, 99))
    print(f"DICOM   {dmag.shape}  mag p99 {np.percentile(dmag,99):.4g}")
    print(f"ESPIRiT {emag.shape}  mag p99 {np.percentile(emag,99):.4g} (rescaled)")

    perm, fl, corr, _ = best_transform(dmag[..., 0], emag[..., 0])
    print(f"\nbest transform: transpose{perm} flips{fl}  Dice = {corr:.4f}")
    if corr < 0.9:
        print("  *** WARNING: poor alignment; a shift or a different convention "
              "may be involved. Comparison below is unreliable.")

    def apply(v4, shift=None):
        t = np.transpose(v4, perm + (3,))
        for a, f in enumerate(fl):
            if f:
                t = np.flip(t, axis=a)
        if shift is not None:
            t = np.roll(t, shift, axis=(0, 1, 2))
        return np.ascontiguousarray(t)

    # flips alone cannot express a translation, and the field maps are visibly
    # offset. Phase correlation on the object masks recovers the integer shift.
    a = (dmag[..., 0] > np.percentile(dmag[..., 0], 60)).astype(np.float32)
    b = (apply(emag)[..., 0] > np.percentile(emag[..., 0], 60)).astype(np.float32)
    FA, FB = np.fft.fftn(a), np.fft.fftn(b)
    X = FA * np.conj(FB)
    r = np.real(np.fft.ifftn(X / np.maximum(np.abs(X), 1e-12)))
    pk = np.unravel_index(np.argmax(r), r.shape)
    shift = tuple(int(p) - int(s) if p > s // 2 else int(p)
                  for p, s in zip(pk, r.shape))
    print(f"phase-correlation shift: {shift} voxels")

    emag, ephs = apply(emag, shift), apply(ephs, shift)
    bm = emag[..., 0] > np.percentile(emag[..., 0], 60)
    rm = dmag[..., 0] > np.percentile(dmag[..., 0], 60)
    print(f"Dice after shift = {2*(rm & bm).sum()/(rm.sum()+bm.sum()):.4f}")

    fd = field_from_phase(dphs, dmag, tes)
    fe = field_from_phase(ephs, emag, tes)
    body = dmag[..., 0] > np.percentile(dmag[..., 0], 60)

    cf = np.corrcoef(fd[body], fe[body])[0, 1]
    print(f"field-map correlation (in body) = {cf:+.4f}")
    if cf < 0:
        print("  opposite phase convention -> conjugating the ESPIRiT phase")
        ephs = -ephs
        fe = field_from_phase(ephs, emag, tes)
        cf = np.corrcoef(fd[body], fe[body])[0, 1]
        print(f"  after conjugation = {cf:+.4f}")
    print(f"field SD in body: DICOM {1e3*fd[body].std():.1f} ppb, "
          f"ESPIRiT {1e3*fe[body].std():.1f} ppb")

    bd = dmag[..., 0] > np.percentile(dmag[..., 0], 60)
    be = emag[..., 0] > np.percentile(emag[..., 0], 60)
    rd, fld, sld = chi_table(fd, bd, ax, "=== DICOM (vendor coil combination) ===")
    re_, fle, sle = chi_table(fe, be, ax, "=== ESPIRiT (from TWIX) ===")

    json.dump(dict(transform=dict(perm=list(perm), flips=list(map(bool, fl)),
                                  mag_corr=corr, field_corr=float(cf)),
                   dicom=dict(rows=rd, floor=fld, slope=sld),
                   espirit=dict(rows=re_, floor=fle, slope=sle)),
              open(os.path.join(OUT, "chi_espirit.json"), "w"), indent=2, default=float)

    z = dmag.shape[2] // 2
    fig, a = plt.subplots(2, 3, figsize=(13, 7))
    for row, (m, f, nm) in enumerate([(dmag, fd, "DICOM"), (emag, fe, "ESPIRiT")]):
        a[row, 0].imshow(m[:, :, z, 0].T, cmap="gray", origin="lower")
        a[row, 0].set_title(f"{nm} magnitude", fontsize=10)
        im = a[row, 1].imshow(1e3 * f[:, :, z].T, cmap="RdBu_r", origin="lower",
                              vmin=-400, vmax=400)
        a[row, 1].set_title(f"{nm} field (ppb)", fontsize=10)
        plt.colorbar(im, ax=a[row, 1], fraction=0.04)
        a[row, 2].hist(1e3 * f[body], bins=200, range=(-600, 600),
                       color="#26c" if row == 0 else "#c44")
        a[row, 2].set_title(f"{nm} field histogram", fontsize=10)
    for r in range(2):
        for c in range(2):
            a[r, c].axis("off")
    fig.tight_layout()
    p = os.path.join(OUT, "fig_espirit_vs_dicom.png")
    fig.savefig(p, dpi=130)
    print(f"\nwrote chi_espirit.json and {os.path.basename(p)}")


if __name__ == "__main__":
    main()
