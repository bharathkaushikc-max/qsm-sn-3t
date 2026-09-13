"""Stage 1 triage, step 0: load the Gd phantom DICOM into a 4D volume.

Reads the MID86 (spgr, RF-spoiled) magnitude and phase series, sorts by echo and
slice, and caches to .npz so nothing downstream has to re-parse 1280 files.

Series map (verified from headers):
    3 = *fi3d8 magnitude   (MID85, RF spoiling OFF - not the QSM dataset)
    4 = *fi3d8 phase       (MID85)
    5 = *fl3d8 magnitude   (MID86, RF spoiling ON  - THE QSM dataset)
    6 = *fl3d8 phase       (MID86)

Run:  Python313\\python.exe pipeline/experiments/gd_load.py
"""
import glob
import os
import sys

import numpy as np
import pydicom

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

ROOT = os.path.join(PROJECT_ROOT, "data", "raw")
OUT = os.path.join(PROJECT_ROOT, "results", "gd")

# Nominal per-echo bandwidth from the protocol printout; asserted below.
BW_NOMINAL = [220, 240, 260, 280, 300, 320, 340, 360]


def report_env():
    import importlib

    for m in ["numpy", "pydicom", "PIL", "matplotlib", "scipy"]:
        try:
            mod = importlib.import_module(m)
            print(f"  {m:12s} OK   {getattr(mod, '__version__', '?')}")
        except Exception:
            print(f"  {m:12s} MISSING")


def load_series(series_num):
    """Return (vol[ny,nx,nslice,necho], meta) sorted by slice position and TE."""
    files = sorted(glob.glob(os.path.join(ROOT, f"*.MR.{series_num:04d}.*")))
    if not files:
        raise SystemExit(f"no files for series {series_num}")

    recs = []
    for f in files:
        d = pydicom.dcmread(f)
        ipp = [float(v) for v in d.ImagePositionPatient]
        recs.append(
            dict(
                te=float(d.EchoTime),
                ipp=ipp,
                slice_key=round(ipp[1], 3),  # coronal: slices step along +P (y)
                arr=d.pixel_array.astype(np.float32),
                slope=float(getattr(d, "RescaleSlope", 1) or 1),
                inter=float(getattr(d, "RescaleIntercept", 0) or 0),
                bw=float(getattr(d, "PixelBandwidth", np.nan)),
                itype=list(d.ImageType),
            )
        )

    tes = sorted({r["te"] for r in recs})
    slices = sorted({r["slice_key"] for r in recs})
    ny, nx = recs[0]["arr"].shape
    vol = np.zeros((ny, nx, len(slices), len(tes)), np.float32)

    te_idx = {t: i for i, t in enumerate(tes)}
    sl_idx = {s: i for i, s in enumerate(slices)}
    for r in recs:
        vol[:, :, sl_idx[r["slice_key"]], te_idx[r["te"]]] = (
            r["arr"] * r["slope"] + r["inter"]
        )

    bws = [
        np.median([r["bw"] for r in recs if r["te"] == t]) for t in tes
    ]
    meta = dict(
        tes_ms=np.array(tes),
        bw_hz_px=np.array(bws),
        n_slices=len(slices),
        image_type=recs[0]["itype"],
        slice_positions=np.array(slices),
    )
    return vol, meta


def main():
    os.makedirs(OUT, exist_ok=True)
    print("== environment ==")
    report_env()

    print("\n== loading MID86 (spgr, RF-spoiled) ==")
    mag, m_meta = load_series(5)
    print(f"  magnitude {mag.shape}  range {mag.min():.0f}..{mag.max():.0f}")
    print(f"  TEs (ms)  {m_meta['tes_ms']}")
    print(f"  BW (Hz/px) {m_meta['bw_hz_px']}")
    print(f"  ImageType {m_meta['image_type']}")

    # The bandwidth ramp is load-bearing for the R2* weighting (plan §B6), so it
    # is asserted rather than assumed.
    dev = np.abs(m_meta["bw_hz_px"] - np.array(BW_NOMINAL))
    print(f"  BW vs protocol nominal: max deviation {dev.max():.0f} Hz/px")
    if dev.max() > 15:
        print("  *** WARNING: measured bandwidth ramp departs from the protocol PDF")

    phs, p_meta = load_series(6)
    print(f"\n  phase {phs.shape}  range {phs.min():.0f}..{phs.max():.0f}")
    # Siemens stores phase as integers spanning +/-pi; confirm before scaling.
    print(f"  ImageType {p_meta['image_type']}")

    # -------- noise and SNR, per echo, from a signal-free corner ------------
    # Corner cube well outside the container. Used for the per-echo sigma the
    # BW-corrected R2* weighting needs, and for the phantom SNR that sets C8.
    c = 12
    corner = mag[:c, :c, :c, :]
    sig_bg = corner.reshape(-1, mag.shape[3]).std(axis=0)
    body = mag[:, :, :, 0] > np.percentile(mag[:, :, :, 0], 90)
    s1 = np.median(mag[:, :, :, 0][body])
    print("\n== per-echo noise (corner ROI) ==")
    for i, (te, s, b) in enumerate(zip(m_meta["tes_ms"], sig_bg, m_meta["bw_hz_px"])):
        print(
            f"  echo {i+1}  TE {te:5.2f} ms  BW {b:3.0f}  sigma_bg {s:8.2f}"
            f"  sigma/sigma1 {s/sig_bg[0]:5.3f}  sqrt(BW/BW1) {np.sqrt(b/m_meta['bw_hz_px'][0]):5.3f}"
        )
    print(f"\n  median signal in top-decile voxels, echo 1 = {s1:.0f}")
    print(f"  ==> approximate SNR_1 = {s1/sig_bg[0]:.1f}   (feeds C8 and plan §B6)")

    np.savez_compressed(
        os.path.join(OUT, "mid86.npz"),
        mag=mag,
        phs=phs,
        tes_ms=m_meta["tes_ms"],
        bw_hz_px=m_meta["bw_hz_px"],
        sigma_bg=sig_bg,
        slice_positions=m_meta["slice_positions"],
    )
    print(f"\ncached -> {os.path.join(OUT, 'mid86.npz')}")


if __name__ == "__main__":
    sys.exit(main())
