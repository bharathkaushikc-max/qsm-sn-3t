"""Stage 1 triage, step 3 (attempt 3): marker-based watershed on the gradient.

TWO PREVIOUS FAILURES, both instructive:
  1. Threshold "brighter than agar" -> tube A is at agar intensity (Gd is a T1
     agent; signal peaks near 0.25 mM and falls either side), so A was invisible.
  2. Threshold LOW to find the dark polypropylene walls, then label connected
     components -> the walls have partial-volume pinholes at 1 mm, so all six
     seeds landed in a single 988k-voxel blob.

WHY WATERSHED WORKS WHERE BOTH FAILED. It needs a wall that is a RIDGE in the
gradient, not a sealed barrier in a binary mask. A pinhole one voxel wide is still
a ridge. Seeding it with the six manual marks plus a background marker means the
tubes compete for territory and none can swallow another.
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
VOX = 1.0
NOMINAL_ML = 17.0


def main():
    with open(os.path.join(OUT, "tube_marks.json"), encoding="utf-8-sig") as fh:
        marks = json.load(fh)["marks"]
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, tes = d["mag"], d["tes_ms"]
    e1 = mag[:, :, :, 0].astype(np.float32)

    # container mask (needed so the background marker sits in agar, not in air)
    noise = float(np.percentile(e1, 5))
    cont = ndimage.binary_fill_holes(e1 > (noise + 0.25*(np.percentile(e1, 99)-noise)))
    lab_c, nc = ndimage.label(cont)
    if nc > 1:
        s = ndimage.sum(cont, lab_c, range(1, nc+1))
        cont = lab_c == (int(np.argmax(s)) + 1)
    print(f"container {cont.sum()} voxels")

    # gradient magnitude: the tube walls are ridges here whatever the contents
    sm = ndimage.gaussian_filter(e1, 0.8)
    gx, gy, gz = np.gradient(sm)
    grad = np.sqrt(gx**2 + gy**2 + gz**2)
    g8 = np.clip(grad / np.percentile(grad[cont], 99) * 255, 0, 255).astype(np.uint8)

    # markers: 1..6 at the seeds (small spheres), 7 = background agar
    markers = np.zeros(e1.shape, np.int16)
    seeds = {}
    for i, L in enumerate(LET, start=1):
        s = tuple(int(round(marks[L][k])) for k in ("d0", "d1", "d2"))
        seeds[L] = s
        markers[s[0]-1:s[0]+2, s[1]-1:s[1]+2, s[2]-1:s[2]+2] = i

    seedmap = np.zeros(e1.shape, bool)
    for s in seeds.values():
        seedmap[s] = True
    dist = ndimage.distance_transform_edt(~seedmap)
    bg = cont & (dist > 30)
    markers[bg] = 7
    print(f"background marker: {bg.sum()} voxels (>30 mm from every seed)")

    ws = ndimage.watershed_ift(g8, markers)

    sig = np.array([mag[:12, :12, :12, e].std() for e in range(mag.shape[3])])
    rows, masks = [], {}
    for i, L in enumerate(LET, start=1):
        m = (ws == i) & cont
        m = ndimage.binary_opening(m, np.ones((3, 3, 3)))
        lb, nn = ndimage.label(m)
        if nn > 1:                                  # keep the piece holding the seed
            m = lb == lb[seeds[L]]
        if m.sum() < 500:
            print(f"  {L}: watershed region too small ({m.sum()}), skipped"); continue
        masks[L] = m

        idx = np.array(np.nonzero(m)).T.astype(float)
        cen = idx.mean(0)
        w, v = np.linalg.eigh(np.cov((idx - cen).T))
        axis = v[:, np.argmax(w)]
        proj = (idx - cen) @ axis
        perp = np.linalg.norm(idx - cen - np.outer(proj, axis), axis=1)
        length = float(proj.max() - proj.min())
        radius = float(np.percentile(perp, 99))
        cos_t = abs(axis[0])
        theta = float(np.degrees(np.arccos(np.clip(cos_t, 0, 1))))

        filled = ndimage.binary_fill_holes(m)
        voids = filled & ~m
        vl, vn = ndimage.label(voids)
        nb, b_d, b_rad = 0.0, 0.0, np.nan
        if vn:
            vs = ndimage.sum(voids, vl, range(1, vn+1))
            j = int(np.argmax(vs)) + 1
            nb = float(vs[j-1])
            if nb >= 4:
                bc = np.array(ndimage.center_of_mass(vl == j))
                rel = bc - cen
                b_d = 2*(3*nb*VOX**3/(4*np.pi))**(1/3)
                b_rad = float(np.linalg.norm(rel - np.dot(rel, axis)*axis))

        core = m & (ndimage.distance_transform_edt(m) > 3.0)
        if core.sum() < 100:
            core = m
        S = np.stack([mag[:, :, :, e][core] for e in range(mag.shape[3])], 1).astype(float)
        S = S[S.min(1) > 5*sig[0]]
        y = np.log(S); wgt = S**2/(sig**2)[None, :]; t = tes[None, :]
        Sw, Swx, Swy = wgt.sum(1), (wgt*t).sum(1), (wgt*y).sum(1)
        Swxx, Swxy = (wgt*t*t).sum(1), (wgt*t*y).sum(1)
        den = Sw*Swxx - Swx**2
        r2s = -np.where(np.abs(den) > 1e-12, (Sw*Swxy-Swx*Swy)/np.where(den == 0, 1, den), 0)*1000

        rows.append(dict(tube=L, gd=GD[L], nvox=int(m.sum()),
                         vol_count_ml=m.sum()*VOX**3/1000.0,
                         vol_cyl_ml=float(np.pi*radius**2*length/1000.0),
                         centroid=cen.tolist(), axis=axis.tolist(),
                         theta_deg=theta, internal_factor=float((3*cos_t**2-1)/6),
                         radius_mm=radius, length_mm=length,
                         bubble_nvox=int(nb), bubble_d_mm=float(b_d),
                         bubble_radial_mm=b_rad,
                         r2s_hz=float(np.median(r2s)), core_vox=int(core.sum()),
                         mean_e1=float(e1[m].mean())))

    print(f"\n{'tube':>4} {'[Gd]':>6} {'vol ct':>7} {'vol cyl':>8} {'rad':>5} {'len':>6} "
          f"{'thetaB0':>8} {'(3c2-1)/6':>10} {'bub d':>6} {'bub r':>6} {'R2*':>7} {'meanE1':>7}")
    print("-"*104)
    for r in rows:
        br = f"{r['bubble_radial_mm']:.1f}" if np.isfinite(r['bubble_radial_mm']) else "   -"
        print(f"{r['tube']:>4} {r['gd']:>6.3f} {r['vol_count_ml']:>7.2f} {r['vol_cyl_ml']:>8.2f} "
              f"{r['radius_mm']:>5.1f} {r['length_mm']:>6.1f} {r['theta_deg']:>7.1f}d "
              f"{r['internal_factor']:>10.4f} {r['bubble_d_mm']:>6.1f} {br:>6} "
              f"{r['r2s_hz']:>7.2f} {r['mean_e1']:>7.0f}")

    ok = [r for r in rows if 8 < r['vol_count_ml'] < 30]
    print(f"\nplausible tube volumes (8-30 mL): {len(ok)}/6")
    if len(rows) >= 4:
        g = np.array([r['gd'] for r in rows]); q = np.array([r['r2s_hz'] for r in rows])
        A_ = np.vstack([np.ones_like(g), g]).T
        coef, *_ = np.linalg.lstsq(A_, q, rcond=None)
        pred = A_@coef
        r2 = 1 - ((q-pred)**2).sum()/max(((q-q.mean())**2).sum(), 1e-12)
        print(f"R2* vs [Gd]: slope {coef[1]:.2f} Hz/mM  intercept {coef[0]:.2f} Hz  r2 {r2:.3f}")
        print(f"  literature ~5 Hz/mM | monotonic? "
              f"{'YES' if np.all(np.diff(q[np.argsort(g)]) > -0.5) else 'NO'}")
        vc = np.array([r['vol_count_ml'] for r in rows])
        print(f"  fill vs {NOMINAL_ML} mL: " + ", ".join(f"{r['tube']} {r['vol_count_ml']:.1f}" for r in rows))

    # visual check
    base = np.clip(e1[:, 96, :]/np.percentile(e1, 99.5), 0, 1)
    rgb = np.stack([base]*3, -1)
    cols = dict(A=(1,.3,.3), B=(1,.7,.2), C=(1,1,.3), D=(.3,1,.5), E=(.3,.8,1), F=(.9,.5,1))
    for L, m in masks.items():
        sl = m[:, 96, :]
        for c in range(3):
            rgb[..., c] = np.where(sl, 0.45*rgb[..., c] + 0.55*cols[L][c], rgb[..., c])
    Image.fromarray((rgb*255).astype(np.uint8)).resize(
        (rgb.shape[1]*5, rgb.shape[0]*5), Image.NEAREST).save(
        os.path.join(OUT, "seg3_check_d1_96.png"))

    json.dump(rows, open(os.path.join(OUT, "tube_geometry3.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(OUT, "tube_masks3.npz"), **masks)
    print("\nwrote tube_geometry3.json, tube_masks3.npz, seg3_check_d1_96.png")


if __name__ == "__main__":
    main()
