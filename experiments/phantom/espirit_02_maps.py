"""Step 2: ESPIRiT coil sensitivity maps from the MID86 TWIX.

Why ESPIRiT rather than sum-of-squares: SoS combines magnitudes and discards
phase entirely, which for QSM discards the whole signal. ESPIRiT estimates each
coil's complex sensitivity from the k-space centre, then combines coherently so
the result stays complex.

Geometry. The data is 3D Cartesian and fully sampled (PAT off), stored as
Col(192) x Cha(32) x Lin(192) x Par(80) per echo. An inverse FFT along the
readout (Col) decouples the volume into 192 independent 2D problems in
(Lin, Par) -- which is what "do it slice to slice" means for 3D data. Doing
ESPIRiT in full 3D would need 3D kernel maps of 192x192x80x32xNk, hundreds of
GB, so the slice decomposition is a memory necessity, not a shortcut.

Algorithm per slice:
  1. take a calibration block from the k-space centre
  2. build the block-Hankel matrix of overlapping k x k patches across coils
  3. SVD; keep the row space above a singular-value threshold
  4. reshape those vectors into k-space kernels, zero-pad, FFT to image space
  5. at each pixel the dominant eigenvector of G G^H is the sensitivity
  6. fix the arbitrary global phase against a reference coil

Step 5 uses power iteration rather than a full eigendecomposition: only the
leading eigenvector is needed, and power iteration is two batched matmuls per
step against ~3 million 32x32 eigendecompositions.

Run with SLICES set to a small number first to benchmark; set to None for all.

Writes: results/gd/espirit_maps.npz (or a _test file when SLICES is set)
"""
import os
import sys
import time

import mapvbvd
import numpy as np

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

RAW = os.path.join(PROJECT_ROOT, "data", "raw", "meas_MID86_spgr_FID96915.dat")
OUT = os.path.join(PROJECT_ROOT, "results", "gd")

CAL = 24          # calibration block, k-space centre (Lin x Par)
KERN = 6          # ESPIRiT kernel size
SV_THRESH = 0.02  # singular values kept, relative to the largest
EIG_THRESH = 0.90 # pixels trusted as inside the object
N_POWER = 12      # power iterations for the dominant eigenvector

SLICES = int(sys.argv[1]) if len(sys.argv) > 1 else None


def ifft_c(x, axes):
    """Centred inverse FFT."""
    return np.fft.fftshift(
        np.fft.ifftn(np.fft.ifftshift(x, axes=axes), axes=axes, norm="ortho"),
        axes=axes)


def espirit_slice(ksp, nx, ny):
    """ksp: (Cha, Lin, Par) fully-sampled 2D k-space -> maps (Cha, nx, ny)."""
    nc = ksp.shape[0]
    cx, cy = ksp.shape[1] // 2, ksp.shape[2] // 2
    hx, hy = min(CAL, ksp.shape[1]) // 2, min(CAL, ksp.shape[2]) // 2
    cal = ksp[:, cx - hx:cx + hx, cy - hy:cy + hy]           # (Cha, Cx, Cy)

    # block-Hankel: every KERN x KERN patch, flattened across coils
    Cx, Cy = cal.shape[1], cal.shape[2]
    px, py = Cx - KERN + 1, Cy - KERN + 1
    if px < 1 or py < 1:
        raise ValueError("calibration block smaller than the kernel")
    A = np.empty((px * py, nc * KERN * KERN), dtype=np.complex64)
    r = 0
    for i in range(px):
        for j in range(py):
            A[r] = cal[:, i:i + KERN, j:j + KERN].reshape(-1)
            r += 1

    _, s, Vh = np.linalg.svd(A, full_matrices=False)
    nk = max(int(np.sum(s > SV_THRESH * s[0])), 1)
    V = Vh[:nk].conj().T.reshape(nc, KERN, KERN, nk)         # kernels

    # kernels -> image space. The absolute scale here depends on the FFT and
    # kernel-size convention; only the RELATIVE eigenvalue is used (for the
    # object mask), and the eigenVECTOR -- the sensitivity -- is scale-free.
    G = np.zeros((nc, nx, ny, nk), dtype=np.complex64)
    sx, sy = (nx - KERN) // 2, (ny - KERN) // 2
    G[:, sx:sx + KERN, sy:sy + KERN, :] = V[:, ::-1, ::-1, :].conj()
    G = ifft_c(G, axes=(1, 2)) * (np.sqrt(nx * ny) / KERN)

    # dominant left singular vector of G_p (nc x nk) at every pixel
    Gp = G.transpose(1, 2, 0, 3).reshape(nx * ny, nc, nk)
    v = Gp[:, :, :1].copy()
    nrm = np.linalg.norm(v, axis=1, keepdims=True)
    v /= np.maximum(nrm, 1e-12)
    for _ in range(N_POWER):
        w = np.matmul(Gp.conj().transpose(0, 2, 1), v)       # (P, nk, 1)
        v = np.matmul(Gp, w)                                 # (P, nc, 1)
        nrm = np.linalg.norm(v, axis=1, keepdims=True)
        v /= np.maximum(nrm, 1e-12)
    # Rayleigh quotient = eigenvalue; high inside the object, ~0 outside.
    # Normalised by a robust maximum so the threshold is convention-independent.
    w = np.matmul(Gp.conj().transpose(0, 2, 1), v)
    lam = np.linalg.norm(w, axis=1).ravel()
    lam = lam / max(float(np.percentile(lam, 99.9)), 1e-12)

    maps = v[:, :, 0].reshape(nx, ny, nc).transpose(2, 0, 1)
    inside = lam.reshape(1, nx, ny) > EIG_THRESH
    maps = maps * inside

    # remove the arbitrary global phase: make the strongest coil real-positive
    ref = maps[np.argmax(np.abs(maps).sum(axis=(1, 2)))]
    ph = np.exp(-1j * np.angle(ref))
    return ((maps * ph[None]).astype(np.complex64), nk,
            float(inside.mean()), lam.reshape(nx, ny).astype(np.float32))


def main():
    t0 = time.time()
    twix = mapvbvd.mapVBVD(RAW, quiet=True)
    if isinstance(twix, (list, tuple)):
        twix = twix[-1]
    twix.image.flagRemoveOS = True
    twix.image.flagIgnoreSeg = True
    twix.image.squeeze = True
    print(f"dims {twix.image.sqzDims} {twix.image.sqzSize}")

    print("loading echo 1 (all coils) ...")
    e1 = np.asarray(twix.image[:, :, :, :, 0]).astype(np.complex64)
    print(f"  echo 1 {e1.shape} {e1.nbytes/1e9:.2f} GB  "
          f"({time.time()-t0:.0f} s)")

    # Col is readout k-space; IFFT it to decouple into independent slices
    e1 = ifft_c(e1, axes=(0,))
    ncol, nc, nlin, npar = e1.shape
    todo = range(ncol) if SLICES is None else range(
        ncol // 2 - SLICES // 2, ncol // 2 - SLICES // 2 + SLICES)

    todo = list(todo)
    maps = np.zeros((len(todo), nc, nlin, npar), dtype=np.complex64)
    lams = np.zeros((len(todo), nlin, npar), dtype=np.float32)
    t1 = time.time()
    for out_i, x in enumerate(todo):
        m, nk, frac, lam = espirit_slice(e1[x], nlin, npar)
        maps[out_i], lams[out_i] = m, lam
        if out_i < 3 or out_i % 24 == 0:
            el = time.time() - t1
            print(f"  slice {x:3d}: {nk:3d} kernels, {100*frac:5.1f}% of pixels "
                  f"in-object, {el:6.1f} s elapsed "
                  f"({el/(out_i+1):.2f} s/slice)")

    # diagnostic: does the ESPIRiT combination reproduce the SoS magnitude,
    # and does the eigenvalue mask actually pick out the phantom?
    mid = len(todo) // 2
    img = ifft_c(e1[todo[mid]], axes=(1, 2))                 # (Cha, Lin, Par)
    sos = np.sqrt((np.abs(img) ** 2).sum(0))
    comb = (np.conj(maps[mid]) * img).sum(0)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.2))
    for a, (d, t) in zip(ax, [
            (sos, "sum-of-squares |I|"),
            (np.abs(comb), "ESPIRiT combined |I|"),
            (np.angle(comb), "ESPIRiT phase (rad)"),
            (lams[mid], "eigenvalue (normalised)")]):
        im = a.imshow(d.T, cmap="gray" if "phase" not in t else "twilight",
                      origin="lower")
        a.set_title(t, fontsize=10); a.axis("off")
        plt.colorbar(im, ax=a, fraction=0.035)
    fig.suptitle(f"ESPIRiT check, readout slice {todo[mid]}")
    fig.tight_layout()
    fp = os.path.join(OUT, "fig_espirit_check.png")
    fig.savefig(fp, dpi=130)
    print(f"\n  diagnostic -> {os.path.basename(fp)}")
    print(f"  eigenvalue percentiles "
          f"{[round(float(np.percentile(lams[mid], q)), 3) for q in (5,25,50,75,95)]}")
    corr = np.corrcoef(sos.ravel(), np.abs(comb).ravel())[0, 1]
    print(f"  corr(SoS, |ESPIRiT|) = {corr:.4f}  "
          f"(should be high -- same object, different combination)")

    dt = time.time() - t1
    n = maps.shape[0]
    print(f"\n{n} slices in {dt:.0f} s ({dt/n:.2f} s/slice)")
    if SLICES:
        print(f"full run projection: {ncol*dt/n/60:.1f} min for {ncol} slices")
        f = os.path.join(OUT, "espirit_maps_test.npz")
    else:
        f = os.path.join(OUT, "espirit_maps.npz")
    np.savez(f, maps=maps, cal=CAL, kern=KERN,
             slices=np.array(list(todo)), ncol=ncol)
    print(f"wrote {os.path.basename(f)} ({os.path.getsize(f)/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
