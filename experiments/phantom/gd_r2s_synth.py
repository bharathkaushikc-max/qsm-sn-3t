"""Is the R2* fit itself biased? Simulate tubes with a KNOWN R2* slope and run
the identical estimator used on the real data.

The real phantom gives 15.77 Hz/mM against a literature ~5, with r2 = 0.995 and
the pipetting confirmed correct. Either the fit is biased or the comparison is
wrong. This settles which: synthesise magnitude decay with a known slope of
5.09 Hz/mM, using the real TEs, the real bandwidth ramp and the measured SNR,
then apply the SAME weighted log-linear fit.

Also tests the specific suspects:
  * bandwidth ramp 219->357 Hz/px (noise rises with echo index)
  * Rician noise floor at the low-signal end of the echo train
  * the T1 dose-response, which makes S0 differ wildly between tubes
"""
import json
import os

import numpy as np

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "gd")
GD = np.array([0.0, 0.05, 0.125, 0.25, 0.5, 1.0])
LET = "ABCDEF"
TRUE_SLOPE = 5.09          # Hz/mM, literature
R2_BASE = 1.5              # Hz, water/agar baseline
TES = np.array([4.21, 9.21, 14.21, 19.21, 24.21, 29.21, 34.21, 39.21])
BW = np.array([219., 239., 260., 280., 299., 322., 338., 357.])


def fit_r2s(S, sig, tes):
    """The exact estimator used on the real data: weighted log-linear, w=S^2/sig^2."""
    y = np.log(np.maximum(S, 1e-6))
    w = S**2 / (sig**2)[None, :]
    t = tes[None, :]
    Sw = w.sum(1); Swx = (w*t).sum(1); Swy = (w*y).sum(1)
    Swxx = (w*t*t).sum(1); Swxy = (w*t*y).sum(1)
    den = Sw*Swxx - Swx**2
    slope = np.where(np.abs(den) > 1e-12, (Sw*Swxy - Swx*Swy)/np.where(den == 0, 1, den), 0)
    return -slope * 1000.0     # ms^-1 -> s^-1


def run(label, s0_per_tube, snr1, rician=True, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    sig1 = s0_per_tube.max() / snr1
    sig = sig1 * np.sqrt(BW / BW[0])          # noise rises as sqrt(bandwidth)
    out = []
    for i, gd in enumerate(GD):
        r2_true = R2_BASE + TRUE_SLOPE * gd
        amp = s0_per_tube[i] * np.exp(-r2_true * TES / 1000.0)
        clean = np.tile(amp, (n, 1))
        if rician:
            re = clean + rng.normal(0, 1, clean.shape) * sig[None, :]
            im = rng.normal(0, 1, clean.shape) * sig[None, :]
            S = np.sqrt(re**2 + im**2)         # magnitude is Rician
        else:
            S = clean + rng.normal(0, 1, clean.shape) * sig[None, :]
        out.append(np.median(fit_r2s(S, sig, TES)))
    out = np.array(out)
    A = np.vstack([np.ones_like(GD), GD]).T
    coef, *_ = np.linalg.lstsq(A, out, rcond=None)
    r2 = 1 - ((out - A@coef)**2).sum()/max(((out-out.mean())**2).sum(), 1e-12)
    print(f"  {label:<38} slope {coef[1]:6.2f} Hz/mM  ({coef[1]/TRUE_SLOPE:4.2f}x true)"
          f"  intercept {coef[0]:5.2f}  r2 {r2:.3f}")
    print(f"      per tube: " + "  ".join(f"{LET[i]} {out[i]:5.2f}" for i in range(6)))
    return coef[1]


def main():
    cyl = {r["tube"]: r for r in json.load(open(os.path.join(OUT, "tube_cylfit.json")))}
    meas_e1 = np.array([cyl[L]["mean_e1"] for L in LET])
    meas_r2 = np.array([cyl[L]["r2s_hz"] for L in LET])

    print("MEASURED on the real phantom:")
    print("      per tube: " + "  ".join(f"{LET[i]} {meas_r2[i]:5.2f}" for i in range(6)))
    A = np.vstack([np.ones_like(GD), GD]).T
    c, *_ = np.linalg.lstsq(A, meas_r2, rcond=None)
    print(f"      slope {c[1]:.2f} Hz/mM ({c[1]/TRUE_SLOPE:.2f}x literature)\n")

    print(f"SIMULATED with a KNOWN slope of {TRUE_SLOPE} Hz/mM:")
    flat = np.full(6, 1000.0)
    run("ideal: flat S0, high SNR, Gaussian", flat, 200, rician=False)
    run("+ Rician magnitude, SNR 200", flat, 200)
    run("+ SNR 50", flat, 50)
    run("+ SNR 20", flat, 20)
    # the real phantom's S0 varies 3.4x between tubes because Gd is a T1 agent
    print(f"\n  real S0 per tube (T1 dose-response): " +
          "  ".join(f"{LET[i]} {meas_e1[i]:.0f}" for i in range(6)))
    run("+ REAL S0 spread, SNR 200", meas_e1, 200, rician=False)
    run("+ REAL S0 spread, Rician, SNR 50", meas_e1, 50)

    print("\n======== VERDICT ========")
    print("If every simulated slope returns ~5.09, the estimator is UNBIASED and the")
    print("real phantom's 15.77 Hz/mM is a genuine physical result -- meaning the")
    print("literature comparison is the wrong one (spin-echo r2 vs gradient-echo R2*,")
    print("or 37 C vs the measured 18.7 C).")
    print("If a simulated slope comes back near 15, the estimator is biased and the")
    print("condition that produces it is the cause.")


if __name__ == "__main__":
    main()
