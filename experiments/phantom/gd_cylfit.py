"""Stage 1 triage, step 3 (attempt 4): fit CYLINDERS instead of segmenting.

Three segmentation attempts failed, each for a different reason:
  1. threshold "brighter than agar"  -> tube A sits AT agar intensity (Gd is a T1
     agent: signal peaks near 0.25 mM and falls either side)
  2. threshold low to find the dark walls, label components -> walls have
     partial-volume pinholes at 1 mm; all six seeds merged into one 988k blob
  3. marker-based watershed on the gradient -> background floods through the same
     pinholes; regions collapsed to 1-4 mL against 17 expected

The mistake was treating this as a segmentation problem. These are cylinders of
KNOWN radius with a KNOWN seed point on each, so it is a model fit with three
free parameters (axis direction and the two offsets of the axis from the seed).
A fit cannot leak, cannot merge two tubes, and cannot swallow the agar.

The axis is found by a direct search: for each candidate direction, walk the line
through the seed and score how far the signal stays homogeneous. Tubes are
homogeneous ALONG their axis and bounded across it, so the true axis maximises
the run length. That works whether the tube is brighter than agar (D) or the same
as it (A), because it uses homogeneity, not contrast.
"""
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "gd")
GD = dict(A=0.0, B=0.05, C=0.125, D=0.25, E=0.5, F=1.0)
LET = "ABCDEF"
R_TUBE = 7.4          # mm, 15 mL centrifuge tube inner radius
R_CORE = 4.5          # mm, sampling radius clear of the partial-volume rim
NOMINAL_ML = 17.0


def sample(vol, pts):
    return ndimage.map_coordinates(vol, [pts[:, i] for i in range(3)], order=1,
                                   mode="constant", cval=0.0)


def find_axis(e1, seed, tol=0.18, max_len=70):
    """Direction whose line through `seed` keeps intensity within tol of I0 longest."""
    I0 = float(ndimage.map_coordinates(e1, [[seed[0]], [seed[1]], [seed[2]]], order=1)[0])
    best = (-1, np.array([1.0, 0, 0]))
    for th in np.arange(0, 180, 4) * np.pi/180:          # polar from dim0
        for ph in np.arange(0, 180, 4) * np.pi/180:       # azimuth in dim1-dim2
            u = np.array([np.cos(th), np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph)])
            run = 0
            for sgn in (1, -1):
                for s in range(1, max_len):
                    p = np.array(seed) + sgn*s*u
                    if np.any(p < 0) or np.any(p >= np.array(e1.shape) - 1):
                        break
                    I = float(ndimage.map_coordinates(e1, [[p[0]], [p[1]], [p[2]]], order=1)[0])
                    if abs(I - I0) > tol*max(I0, 1):
                        break
                    run += 1
            if run > best[0]:
                best = (run, u)
    return best[1], best[0], I0


def refine_centre(e1, seed, u, I0, tol=0.18):
    """Shift the axis perpendicular to u so the cylinder is centred on the tube."""
    tmp = np.array([1.0, 0, 0])
    if abs(np.dot(tmp, u)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    a = np.cross(u, tmp); a /= np.linalg.norm(a)
    b = np.cross(u, a)
    best, bc = -1, np.array(seed, float)
    for da in np.arange(-4, 4.1, 1.0):
        for db in np.arange(-4, 4.1, 1.0):
            c = np.array(seed, float) + da*a + db*b
            pts = c[None, :] + np.outer(np.arange(-40, 41, 2), u)
            v = sample(e1, pts)
            score = np.sum(np.abs(v - I0) <= tol*max(I0, 1))
            if score > best:
                best, bc = score, c
    return bc, a, b


def cylinder_mask(shape, centre, u, a, b, radius, half_len):
    zz = np.arange(-half_len, half_len + 1, 1.0)
    rr = np.arange(-radius, radius + 0.5, 1.0)
    Z, A, B = np.meshgrid(zz, rr, rr, indexing="ij")
    keep = (A**2 + B**2) <= radius**2
    pts = (centre[None, :] + Z[keep][:, None]*u + A[keep][:, None]*a + B[keep][:, None]*b)
    idx = np.round(pts).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    idx = idx[ok]
    m = np.zeros(shape, bool)
    m[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return m


def main():
    with open(os.path.join(OUT, "tube_marks.json"), encoding="utf-8-sig") as fh:
        marks = json.load(fh)["marks"]
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, tes = d["mag"], d["tes_ms"]
    e1 = mag[:, :, :, 0].astype(np.float32)
    sig = np.array([mag[:12, :12, :12, e].std() for e in range(mag.shape[3])])

    rows, cores = [], {}
    for L in LET:
        seed = tuple(float(marks[L][k]) for k in ("d0", "d1", "d2"))
        u, run, I0 = find_axis(e1, seed)
        c, a, b = refine_centre(e1, seed, u, I0)

        # extend along the axis while the signal stays homogeneous
        half = 0
        for s in range(1, 90):
            p = c + s*u; q = c - s*u
            vals = sample(e1, np.vstack([p, q]))
            if np.any(np.abs(vals - I0) > 0.25*max(I0, 1)):
                break
            half = s
        cos_t = abs(u[0])
        theta = float(np.degrees(np.arccos(np.clip(cos_t, 0, 1))))

        core = cylinder_mask(e1.shape, c, u, a, b, R_CORE, half)
        full = cylinder_mask(e1.shape, c, u, a, b, R_TUBE, half)
        cores[L] = core

        S = np.stack([mag[:, :, :, e][core] for e in range(mag.shape[3])], 1).astype(float)
        S = S[S.min(1) > 5*sig[0]]
        y = np.log(S); wgt = S**2/(sig**2)[None, :]; t = tes[None, :]
        Sw, Swx, Swy = wgt.sum(1), (wgt*t).sum(1), (wgt*y).sum(1)
        Swxx, Swxy = (wgt*t*t).sum(1), (wgt*t*y).sum(1)
        den = Sw*Swxx - Swx**2
        r2s = -np.where(np.abs(den) > 1e-12, (Sw*Swxy-Swx*Swy)/np.where(den == 0, 1, den), 0)*1000

        rows.append(dict(tube=L, gd=GD[L], theta_deg=theta,
                         internal_factor=float((3*cos_t**2-1)/6),
                         axis=u.tolist(), centre=c.tolist(),
                         half_len_mm=float(half), run=int(run),
                         vol_cyl_ml=float(np.pi*R_TUBE**2*2*half/1000.0),
                         core_vox=int(core.sum()), full_vox=int(full.sum()),
                         mean_e1=float(e1[core].mean()),
                         r2s_hz=float(np.median(r2s)), n_fit=int(S.shape[0])))

    print(f"\n{'tube':>4} {'[Gd]':>6} {'thetaB0':>8} {'(3c2-1)/6':>10} {'len mm':>7} "
          f"{'vol mL':>7} {'core vox':>9} {'mean E1':>8} {'R2* Hz':>8}")
    print("-"*88)
    for r in rows:
        print(f"{r['tube']:>4} {r['gd']:>6.3f} {r['theta_deg']:>7.1f}d {r['internal_factor']:>10.4f} "
              f"{2*r['half_len_mm']:>7.0f} {r['vol_cyl_ml']:>7.2f} {r['core_vox']:>9d} "
              f"{r['mean_e1']:>8.0f} {r['r2s_hz']:>8.2f}")

    g = np.array([r['gd'] for r in rows]); q = np.array([r['r2s_hz'] for r in rows])
    A_ = np.vstack([np.ones_like(g), g]).T
    coef, *_ = np.linalg.lstsq(A_, q, rcond=None)
    r2 = 1 - ((q - A_@coef)**2).sum()/max(((q-q.mean())**2).sum(), 1e-12)
    print(f"\nR2* vs [Gd]: slope {coef[1]:.2f} Hz/mM  intercept {coef[0]:.2f} Hz  r2 {r2:.3f}")
    print(f"  literature ~5 Hz/mM (Rohrer 2005 plasma 5.2; Sasaki 2005 water 5.09)")
    print(f"  monotonic with [Gd]? {'YES' if np.all(np.diff(q[np.argsort(g)]) > -0.5) else 'NO'}")
    print(f"  mean E1 by [Gd] (expect a T1 peak near 0.25 mM): " +
          ", ".join(f"{r['tube']}={r['mean_e1']:.0f}" for r in rows))

    base = np.clip(e1[:, 96, :]/np.percentile(e1, 99.5), 0, 1)
    rgb = np.stack([base]*3, -1)
    cols = dict(A=(1,.3,.3), B=(1,.7,.2), C=(1,1,.3), D=(.3,1,.5), E=(.3,.8,1), F=(.9,.5,1))
    for L, m in cores.items():
        sl = m[:, 96, :]
        for ch in range(3):
            rgb[..., ch] = np.where(sl, 0.4*rgb[..., ch] + 0.6*cols[L][ch], rgb[..., ch])
    Image.fromarray((rgb*255).astype(np.uint8)).resize(
        (rgb.shape[1]*5, rgb.shape[0]*5), Image.NEAREST).save(
        os.path.join(OUT, "cylfit_check_d1_96.png"))

    json.dump(rows, open(os.path.join(OUT, "tube_cylfit.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(OUT, "tube_cores.npz"), **cores)
    print("\nwrote tube_cylfit.json, tube_cores.npz, cylfit_check_d1_96.png")


if __name__ == "__main__":
    main()
