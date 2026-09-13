"""Export the Gd phantom (MID86) to .mat so the MATLAB chain can run on it.

Exports magnitude, phase in radians, TEs, the container mask, and the six
cylinder-core ROIs. Everything downstream (unwrap, V-SHARP, MEDI) then runs on
the project's own validated MATLAB utilities rather than a reimplementation.
"""
import json
import os

import numpy as np
from scipy import io as sio
from scipy import ndimage

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "gd")
LET = "ABCDEF"

d = np.load(os.path.join(OUT, "mid86.npz"))
mag, phs_raw, tes, bw = d["mag"], d["phs"], d["tes_ms"], d["bw_hz_px"]

# Siemens integer phase spans +/-4096 for +/-pi
phs = phs_raw.astype(np.float32) / 4096.0 * np.pi
e1 = mag[:, :, :, 0].astype(np.float32)

noise = float(np.percentile(e1, 5))
cont = ndimage.binary_fill_holes(e1 > (noise + 0.25 * (np.percentile(e1, 99) - noise)))
lb, nn = ndimage.label(cont)
if nn > 1:
    s = ndimage.sum(cont, lb, range(1, nn + 1))
    cont = lb == int(np.argmax(s)) + 1
# erode 2 voxels: the outermost shell is partial-volume container wall
cont = ndimage.binary_erosion(cont, np.ones((3, 3, 3)), iterations=2)
print(f"container mask {cont.sum()} voxels ({100*cont.mean():.1f}% of FOV)")

cores = np.load(os.path.join(OUT, "tube_cores.npz"))
cyl = {r["tube"]: r for r in json.load(open(os.path.join(OUT, "tube_cylfit.json")))}
core_stack = np.zeros(e1.shape, np.uint8)
for i, L in enumerate(LET, start=1):
    core_stack[cores[L]] = i
    print(f"  {L}: {cores[L].sum()} core voxels, theta {cyl[L]['theta_deg']:.0f} deg")

sio.savemat(
    os.path.join(OUT, "mid86_for_matlab.mat"),
    dict(
        mag=mag.astype(np.float32),
        phs=phs.astype(np.float32),
        te_ms=tes.astype(np.float64),
        bw_hz_px=bw.astype(np.float64),
        mask=cont.astype(np.uint8),
        cores=core_stack,
        B0_T=2.8941,
        B0_dir=np.array([1.0, 0.0, 0.0]),   # coronal slab: B0 lies along dim1 of the array
        voxel_mm=np.array([1.0, 1.0, 1.0]),
        gd_mM=np.array([cyl[L]["gd"] for L in LET]),
        theta_deg=np.array([cyl[L]["theta_deg"] for L in LET]),
        gfac=np.array([cyl[L]["internal_factor"] for L in LET]),
    ),
    do_compression=True,
)
p = os.path.join(OUT, "mid86_for_matlab.mat")
print(f"\nwrote {p}  ({os.path.getsize(p)/1e6:.0f} MB)")
