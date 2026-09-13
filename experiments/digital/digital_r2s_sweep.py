"""R2* degradation across the same conditions as the chi sweep.

The chi sweep could not answer this: degrade_task.m sets R2s = 20*(B0/2.89)
UNIFORMLY over the mask, so the digital SN has exactly the same R2* as
everything around it. With no R2* contrast there is no partial-volume dilution
and any "recovery" would come back at 100% by construction.

Ground truth instead comes from the Challenge's OWN provided multi-echo
magnitude (Stage1/Sim1/Magnitude.nii.gz, 4 echoes), which does carry
tissue-varying R2*. Nothing here is invented: the R2* map is fitted from data
the Challenge shipped.

The Challenge is a 7 T simulation -- B0 = 7 T, TE = 4/12/20/28 ms, 1 mm iso,
FOV 164x205x205 (Marques et al., MRM 2021). R2* scales roughly linearly with
B0, so the 2.89 T conditions use R2*_7T * 2.89/7. That scaling is the one
modelling assumption in this script and it is stated in the output.

Chain per condition, in the order the physics happens:
    S(TE) = S0 * exp(-R2*_cond * TE)   at 1 mm
    -> box-average the SIGNAL to the target resolution  (partial volume enters
       here, on the signal, not on the rate -- which is the whole point)
    -> add complex noise at the condition's SNR
    -> same |S|^2-weighted log-linear fit used everywhere else
    -> mean over the SN ROI

"True" at each resolution follows the chi sweep's convention exactly: the
box-averaged ground-truth map, sampled on the nearest-neighbour-downsampled SN
label. That is what load_condition() does for chi.

Writes: results/degrade/r2s_sweep.json
"""
import json
import os

import nibabel as nib
import numpy as np
import scipy.io as sio

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

ROOT = os.path.join(PROJECT_ROOT, "data", "qsm_challenge2", "Stage1")
OUT = os.path.join(PROJECT_ROOT, "results", "degrade")
B0_CHALLENGE = 7.0
TE_CHALLENGE = np.array([4.0, 12.0, 20.0, 28.0])
NOISE_CAL = 2.70 / 2.891
N_SEED = 10

# label, B0, voxel size, TEs (ms), SNR (inf = noiseless)
COND = [
    ("3 T, 1 mm (noiseless)",   2.89, 1, [4, 12, 20, 28, 36], np.inf),
    ("7 T, 1 mm",               7.00, 1, [2, 5, 8, 11, 14],   5.75),
    ("3 T, 1 mm (SNR-matched)", 2.89, 1, [4, 12, 20, 28, 36], 19.0),
    ("3 T, 2 mm (noiseless)",   2.89, 2, [4, 12, 20, 28, 36], np.inf),
    ("7 T, 2 mm",               7.00, 2, [2, 5, 8, 11, 14],   46.0),
]


def box2(V):
    s = 2 * (np.array(V.shape[:3]) // 2)
    V = V[:s[0], :s[1], :s[2]]
    return 0.125 * sum(V[a::2, b::2, c::2] for a in (0, 1)
                       for b in (0, 1) for c in (0, 1))


def wls_r2s(S, TE, w):
    """|S|^2-weighted log-linear fit, the estimator used throughout."""
    y = np.log(np.maximum(S, 1e-6))
    t = TE - TE.mean()
    Sw = w.sum(-1); Swx = (w * t).sum(-1); Swy = (w * y).sum(-1)
    Swxx = (w * t * t).sum(-1); Swxy = (w * t * y).sum(-1)
    den = Sw * Swxx - Swx ** 2
    sl = np.where(np.abs(den) > 1e-12,
                  (Sw * Swxy - Swx * Swy) / np.where(den == 0, 1, den), 0)
    return -1e3 * sl          # per ms -> Hz


def main():
    print("loading Challenge Sim1 ...")
    mag = np.asarray(nib.load(os.path.join(ROOT, "Sim1", "Magnitude.nii.gz")
                              ).dataobj, dtype=np.float32)
    seg = np.round(np.asarray(nib.load(
        os.path.join(ROOT, "Sim1GT", "Segmentation.nii.gz")).dataobj)).astype(np.int16)
    msk = np.asarray(nib.load(os.path.join(
        ROOT, "Sim1", "MaskBrainExtracted.nii.gz")).dataobj) > 0.5
    L = sio.loadmat(os.path.join(ROOT, "Sim1GT", "label.mat"),
                    squeeze_me=True, struct_as_record=False)["label"]
    names = [str(x.name).strip() for x in L]
    sn_code = names.index("SNandSTN") + 1

    # ground-truth R2* and S0 at 7 T, from the Challenge's own magnitude
    r2s7 = wls_r2s(mag, TE_CHALLENGE, mag ** 2)
    lg = np.log(np.maximum(mag, 1e-6))
    S0 = np.exp(np.average(lg + (r2s7[..., None] / 1e3) * TE_CHALLENGE,
                           weights=mag ** 2, axis=-1)).astype(np.float32)
    del mag, lg

    r2s7 = np.clip(r2s7, 0, 300).astype(np.float32) * msk
    S0 = S0.astype(np.float32) * msk
    sn1 = (seg == sn_code) & msk
    print(f"ground truth at 7 T: SN R2* = {r2s7[sn1].mean():.2f} Hz "
          f"({sn1.sum()} voxels), WM {r2s7[(seg==8)&msk].mean():.2f} Hz")
    print(f"assumed scaling R2*(B0) = R2*(7T) * B0/7\n")

    # degrade_config sets S0 = 1000 UNIFORMLY and sigma = 1000/snr, so the SNR
    # is per-voxel at typical tissue signal. Match that with the median S0
    # rather than the peak (S0 here is nearly uniform: p99/median = 1.16).
    peak = float(np.median(S0[msk]))
    rows = []
    for name, B0, ds, TEs, snr in COND:
        TEs = np.array(TEs, dtype=float)
        scale = B0 / B0_CHALLENGE
        r2c = r2s7 * scale                      # true rate at this field

        if ds == 1:
            r2_true_map, sn_roi, s0 = r2c, sn1, S0
        else:
            r2_true_map = box2(r2c)
            s0 = box2(S0)
            sz = 2 * (np.array(seg.shape) // 2)
            sn_roi = ((seg[:sz[0]:2, :sz[1]:2, :sz[2]:2] == sn_code)
                      & (box2(msk.astype(np.float32)) > 0.5))
        true = float(r2_true_map[sn_roi].mean())

        # forward-simulate the signal at 1 mm, then average the SIGNAL down
        sig = peak / snr * NOISE_CAL if np.isfinite(snr) else 0.0
        reps = N_SEED if sig > 0 else 1
        meas = []
        for rep in range(reps):
            rng = np.random.default_rng(9000 + 97 * len(rows) + rep)
            Sd, W = [], []
            for te in TEs:
                s = S0 * np.exp(-r2c * te / 1e3)
                if ds == 2:
                    s = box2(s)
                if sig > 0:
                    re = s + rng.normal(0, sig, s.shape).astype(np.float32)
                    im = rng.normal(0, sig, s.shape).astype(np.float32)
                    s = np.sqrt(re * re + im * im)      # magnitude is Rician
                Sd.append(s); W.append(s * s)
            Sd = np.stack(Sd, -1); W = np.stack(W, -1)
            fit = wls_r2s(Sd[sn_roi], TEs, W[sn_roi])
            meas.append(float(np.mean(fit)))
            del Sd, W

        m, sd = float(np.mean(meas)), float(np.std(meas))
        rows.append(dict(name=name, B0=B0, ds=ds, snr=None if not np.isfinite(snr)
                         else snr, true=true, meas=m, sd=sd, n=reps,
                         nvox=int(sn_roi.sum()), recov=100 * m / true))
        print(f"{name:>24}  true {true:7.2f}  meas {m:7.2f} ± {sd:4.2f} Hz  "
              f"({100*m/true:5.1f}%)  n_vox {sn_roi.sum()}")

    json.dump(dict(B0_challenge=B0_CHALLENGE, TE_challenge=TE_CHALLENGE.tolist(),
                   noise_cal=NOISE_CAL, rows=rows),
              open(os.path.join(OUT, "r2s_sweep.json"), "w"), indent=2)
    print(f"\nwrote r2s_sweep.json")


if __name__ == "__main__":
    main()
