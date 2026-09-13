"""Step 3: full ESPIRiT reconstruction of the MID86 phantom TWIX.

Estimates coil sensitivities once from echo 1, then applies them to all eight
echoes. Sensitivities do not depend on echo time, so one set of maps is correct
for the whole train and it avoids eight ESPIRiT runs.

Combination is the matched filter I = sum_c conj(S_c) I_c with sum_c |S_c|^2 = 1
(the power iteration returns a unit-norm eigenvector, so that holds by
construction). Unlike sum-of-squares this keeps the result complex, which is
the entire reason for doing it: QSM needs phase.

MASKING: the ESPIRiT eigenvalue would normally mark where the sensitivity model
is valid, but its absolute scale depends on the kernel/FFT normalisation
convention and here it saturates near 1 across the whole FOV. Rather than tune
a convention-dependent threshold, no mask is applied -- the downstream analysis
already restricts to a magnitude-based body mask, so voxels in air never enter
any measurement.

Output layout matches mid86.npz (mag, phs, tes_ms) so the existing chain can be
pointed at it unchanged. Phase is stored in radians here, NOT in the DICOM
integer convention -- gd_espirit_chi.py accounts for that.

Runtime ~30 min. Writes: results/gd/mid86_espirit.npz
"""
import os
import time

import mapvbvd
import numpy as np

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

RAW = os.path.join(PROJECT_ROOT, "data", "raw", "meas_MID86_spgr_FID96915.dat")
OUT = os.path.join(PROJECT_ROOT, "results", "gd")

CAL, KERN, SV_THRESH, N_POWER = 24, 6, 0.02, 12
TES = np.array([4.21, 9.21, 14.21, 19.21, 24.21, 29.21, 34.21, 39.21])


def ifft_c(x, axes):
    return np.fft.fftshift(
        np.fft.ifftn(np.fft.ifftshift(x, axes=axes), axes=axes, norm="ortho"),
        axes=axes)


def espirit_slice(ksp, nx, ny):
    nc = ksp.shape[0]
    cx, cy = ksp.shape[1] // 2, ksp.shape[2] // 2
    hx, hy = min(CAL, ksp.shape[1]) // 2, min(CAL, ksp.shape[2]) // 2
    cal = ksp[:, cx - hx:cx + hx, cy - hy:cy + hy]

    Cx, Cy = cal.shape[1], cal.shape[2]
    px, py = Cx - KERN + 1, Cy - KERN + 1
    A = np.empty((px * py, nc * KERN * KERN), dtype=np.complex64)
    r = 0
    for i in range(px):
        for j in range(py):
            A[r] = cal[:, i:i + KERN, j:j + KERN].reshape(-1)
            r += 1

    _, s, Vh = np.linalg.svd(A, full_matrices=False)
    nk = max(int(np.sum(s > SV_THRESH * s[0])), 1)
    V = Vh[:nk].conj().T.reshape(nc, KERN, KERN, nk)

    G = np.zeros((nc, nx, ny, nk), dtype=np.complex64)
    sx, sy = (nx - KERN) // 2, (ny - KERN) // 2
    G[:, sx:sx + KERN, sy:sy + KERN, :] = V[:, ::-1, ::-1, :].conj()
    G = ifft_c(G, axes=(1, 2)) * (np.sqrt(nx * ny) / KERN)

    Gp = G.transpose(1, 2, 0, 3).reshape(nx * ny, nc, nk)
    v = Gp[:, :, :1].copy()
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    for _ in range(N_POWER):
        w = np.matmul(Gp.conj().transpose(0, 2, 1), v)
        v = np.matmul(Gp, w)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    maps = v[:, :, 0].reshape(nx, ny, nc).transpose(2, 0, 1)
    ref = maps[np.argmax(np.abs(maps).sum(axis=(1, 2)))]
    return (maps * np.exp(-1j * np.angle(ref))[None]).astype(np.complex64), nk


def main():
    t0 = time.time()
    twix = mapvbvd.mapVBVD(RAW, quiet=True)
    if isinstance(twix, (list, tuple)):
        twix = twix[-1]
    twix.image.flagRemoveOS = True
    twix.image.flagIgnoreSeg = True
    twix.image.squeeze = True
    ncol, nc, nlin, npar, neco = [int(s) for s in twix.image.sqzSize]
    print(f"dims Col{ncol} Cha{nc} Lin{nlin} Par{npar} Eco{neco}")

    print("\n[1/3] echo 1 -> sensitivity maps")
    e1 = ifft_c(np.asarray(twix.image[:, :, :, :, 0]).astype(np.complex64),
                axes=(0,))
    maps = np.zeros((ncol, nc, nlin, npar), dtype=np.complex64)
    t1 = time.time()
    for x in range(ncol):
        maps[x], nk = espirit_slice(e1[x], nlin, npar)
        if x % 32 == 0:
            el = time.time() - t1
            print(f"    slice {x:3d}/{ncol}  {nk:3d} kernels  "
                  f"{el/60:5.1f} min elapsed, {el/(x+1)*(ncol-x-1)/60:5.1f} min left")
    del e1
    print(f"    maps done in {(time.time()-t1)/60:.1f} min")

    print("\n[2/3] combining all echoes")
    comb = np.zeros((ncol, nlin, npar, neco), dtype=np.complex64)
    for e in range(neco):
        te0 = time.time()
        d = ifft_c(np.asarray(twix.image[:, :, :, :, e]).astype(np.complex64),
                   axes=(0,))
        d = ifft_c(d, axes=(2, 3))                    # Lin, Par -> image space
        comb[..., e] = np.einsum("xcyz,xcyz->xyz", np.conj(maps), d)
        del d
        print(f"    echo {e+1}/{neco}  TE {TES[e]:5.2f} ms  "
              f"{time.time()-te0:.0f} s")

    print("\n[3/3] writing")
    mag = np.abs(comb).astype(np.float32)
    phs = np.angle(comb).astype(np.float32)           # RADIANS, not DICOM ints
    f = os.path.join(OUT, "mid86_espirit.npz")
    np.savez(f, mag=mag, phs=phs, tes_ms=TES,
             note="phase in RADIANS; ESPIRiT coil combination from TWIX")
    print(f"    {f}  ({os.path.getsize(f)/1e9:.2f} GB)")
    print(f"    mag {mag.shape} range {mag.min():.3g}..{mag.max():.3g}")
    print(f"    phs range {phs.min():+.3f}..{phs.max():+.3f} rad")
    print(f"\ntotal {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
