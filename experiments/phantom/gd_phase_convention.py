"""Test the phase-scaling convention three ways, against known chemistry.

Pete's point: Siemens phase is stored as unsigned 0..4095 and must map to
-pi..+pi. That is correct, and it is worth testing rather than asserting.

What the DICOM headers say (series 6, the MID86 phase series):
    BitsStored 12, PixelRepresentation 0 (unsigned)  -> raw pixels are 0..4095
    RescaleSlope 2, RescaleIntercept -4096

gd_load.py applies `arr * slope + intercept` at load, so what is stored in
mid86.npz is ALREADY -4096..+4094, not 0..4095. The subsequent /4096*pi then
completes the map to -pi..+pi.

Three variants:
  A  current      p_stored / 4096 * pi                     (p_stored signed)
  B  Pete, on RAW  (raw/4096)*2pi - pi, raw = (p+4096)/2    (undo rescale first)
  C  Pete, applied on top of the rescale (the double-apply mistake):
                   (p_stored/4096)*2pi - pi

A and B are algebraically identical:
    (raw/4096)*2pi - pi  with raw = (p+4096)/2
  = ((p+4096)/8192)*2pi - pi = ((p+4096)/4096)*pi - pi = p/4096*pi
C doubles the phase and adds a constant; the constant cancels in the TE fit but
the doubling does not.

The arbiter is the known chemistry: tube F is 1.0 mM, so chi = 0.340 ppm.

Reads: results/gd/mid86.npz, tube_axes.json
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

REG = {  # centre, marked r, [Gd]
    "A": ((55.83, 105.33, 56.0), 4.12, 0.0),
    "B": ((91.50,  95.67, 56.0), 6.00, 0.05),
    "C": ((108.17, 117.00, 56.0), 3.07, 0.125),
    "D": ((67.17,  80.00, 20.0), 4.67, 0.25),
    "E": ((86.83,  99.67, 20.0), 4.85, 0.5),
    "F": ((105.83, 115.00, 20.0), 4.45, 1.0),
}


def variants(p):
    raw = (p + 4096.0) / 2.0                       # undo the DICOM rescale
    return {
        "A  current: p/4096*pi": p / 4096.0 * np.pi,
        "B  Pete on RAW 0..4095": (raw / 4096.0) * 2 * np.pi - np.pi,
        "C  Pete double-applied": (p / 4096.0) * 2 * np.pi - np.pi,
    }


def main():
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, p, tes = d["mag"], d["phs"].astype(np.float64), d["tes_ms"]
    N = mag.shape[:3]
    ax = {r["tube"]: r for r in json.load(open(os.path.join(OUT, "tube_axes.json")))}

    raw = (p + 4096.0) / 2.0
    print(f"stored in npz : {p.min():.0f} .. {p.max():.0f}")
    print(f"implied raw   : {raw.min():.0f} .. {raw.max():.0f}   "
          f"(unsigned 12-bit, as the header says)\n")

    V = variants(p)
    a, b = V["A  current: p/4096*pi"], V["B  Pete on RAW 0..4095"]
    print(f"A vs B identical? max |A-B| = {np.abs(a - b).max():.3e} rad  "
          f"-> {'IDENTICAL' if np.abs(a - b).max() < 1e-9 else 'DIFFERENT'}")
    for k, v in V.items():
        print(f"  {k:<26} range {v.min():+.4f} .. {v.max():+.4f} rad")
    print()

    te_s = tes * 1e-3
    k = 1.0 / (2 * np.pi * GAMMA * B0 * 1e-6)
    e1 = mag[:, :, :, 0]
    body = e1 > np.percentile(e1, 60)
    ii, jj, kk = np.indices(N)
    w_all = mag.astype(np.float64) ** 2

    def field(phase):
        uph = np.unwrap(phase, axis=-1)

        def fit(idx):
            y = uph[..., idx]; w = w_all[..., idx]
            t = te_s[idx] - te_s[idx].mean()
            Sw = w.sum(-1); Swx = (w * t).sum(-1); Swy = (w * y).sum(-1)
            Swxx = (w * t * t).sum(-1); Swxy = (w * t * y).sum(-1)
            den = Sw * Swxx - Swx ** 2
            return np.where(np.abs(den) > 1e-12,
                            (Sw * Swxy - Swx * Swy) / np.where(den == 0, 1, den), 0) * k

        return 0.5 * (fit(np.arange(0, 8, 2)) + fit(np.arange(1, 8, 2)))

    print(f"{'variant':<26} " + "".join(f"{L:>9}" for L in REG) + f"{'F err':>10}")
    print(f"{'true chi (ppm)':<26} " +
          "".join(f"{CHI_SLOPE*g:>9.3f}" for _, _, g in REG.values()) + f"{'':>10}")
    print("-" * 90)

    for name, phase in V.items():
        f = field(phase)
        row, fval = [], None
        for L, (c, r, gd) in REG.items():
            dist = np.sqrt((ii - c[0]) ** 2 + (jj - c[1]) ** 2 + (kk - c[2]) ** 2)
            roi = (dist <= r) & body
            ring = (dist > r + 2) & (dist <= r + 5) & body
            chi = float(np.median(f[roi]) - np.median(f[ring])) / ax[L]["gfac_new"]
            row.append(chi)
            if L == "F":
                fval = chi
        err = (fval - CHI_SLOPE) / CHI_SLOPE * 100
        print(f"{name:<26} " + "".join(f"{v:>9.3f}" for v in row) + f"{err:>9.1f}%")

    print("\nArbiter is tube F: 1.0 mM gadobutrol = 0.340 ppm by chemistry.")


if __name__ == "__main__":
    main()
