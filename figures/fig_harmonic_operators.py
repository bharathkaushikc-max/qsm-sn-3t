"""FIGURE 2 -- why two standard operators remove the signal in this geometry.

Everything here is computed on a synthetic cylinder whose susceptibility is
KNOWN, so no result depends on the phantom being right. The cylinder is tube F's
own measured geometry: chi = 0.34 ppm, radius 6.2 mm, 37.3 deg to B0.

The argument the figure has to carry, in order:

  (a) The object. A uniform cylinder in a uniform medium.
  (b) The field. Inside it is CONSTANT -- (dchi/6)(3cos^2 theta - 1) -- and that
      is the entire signal being measured. A smooth background is added on top,
      as there would be in any real acquisition.
  (c) What each operator returns along a profile through the cylinder. The
      spherical-mean (SHARP/V-SHARP) operator annihilates a harmonic field, and
      a constant IS harmonic, so the interior is removed along with the
      background. Laplacian unwrapping reconstructs phase from its Laplacian; a
      constant has zero Laplacian, so it cannot come back.
  (d) The consequence for the recovered susceptibility.

This is a MECHANISM figure. The magnitudes quoted in the text (4.10 ppb of
V-SHARP error against 5.85 ppb of signal; 7.01 ppb from Laplacian unwrapping and
a sign reversal on tube F) were measured on the phantom geometry by the MATLAB
chain; this shows why those numbers come out the way they do.

Writes: results/degrade/fig2_harmonic_operators.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "degrade")

N = 128                      # cubic grid, 1 mm voxels
CHI = 0.34                   # ppm, tube F
RADIUS = 6.2                 # mm, as marked
THETA = 37.3                 # deg to B0, as measured
SMV_R = 8.0                  # mm, a typical SHARP kernel radius
GAP, WIDTH = 2.0, 3.0        # reference annulus, as used on the phantom


def dipole_kernel(shape, voxel, b0dir):
    """D(k) = 1/3 - (k.b)^2/|k|^2, DC set to zero."""
    ks = [np.fft.ifftshift(np.arange(-(n // 2), n - n // 2)) / (n * v)
          for n, v in zip(shape, voxel)]
    KX, KY, KZ = np.meshgrid(*ks, indexing="ij")
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    kb = KX * b0dir[0] + KY * b0dir[1] + KZ * b0dir[2]
    with np.errstate(invalid="ignore", divide="ignore"):
        D = 1.0 / 3.0 - (kb ** 2) / K2
    D[K2 == 0] = 0.0
    return D


def smv_kernel(shape, voxel, radius):
    """Spherical mean value kernel: H(k) = 3[sin(kR) - kR cos(kR)] / (kR)^3."""
    ks = [np.fft.ifftshift(np.arange(-(n // 2), n - n // 2)) / (n * v)
          for n, v in zip(shape, voxel)]
    KX, KY, KZ = np.meshgrid(*ks, indexing="ij")
    kr = 2 * np.pi * np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2) * radius
    with np.errstate(invalid="ignore", divide="ignore"):
        H = 3.0 * (np.sin(kr) - kr * np.cos(kr)) / kr ** 3
    H[kr == 0] = 1.0
    return H


def laplacian_eig(shape, voxel):
    ks = [np.fft.ifftshift(np.arange(-(n // 2), n - n // 2)) / n
          for n in shape]
    KX, KY, KZ = np.meshgrid(*ks, indexing="ij")
    return (-4 * np.pi ** 2) * ((KX / voxel[0]) ** 2 + (KY / voxel[1]) ** 2
                                + (KZ / voxel[2]) ** 2)


# ---------------------------------------------------------------- the object
vox = (1.0, 1.0, 1.0)
b0 = np.array([1.0, 0.0, 0.0])
th = np.radians(THETA)
u = np.array([np.cos(th), np.sin(th), 0.0])          # cylinder axis

c = np.array([N / 2.0] * 3)
gx, gy, gz = np.meshgrid(*[np.arange(N) for _ in range(3)], indexing="ij")
dv = np.stack([gx - c[0], gy - c[1], gz - c[2]], -1).astype(np.float32)
t = dv @ u
perp = np.sqrt(np.maximum((dv ** 2).sum(-1) - t ** 2, 0.0))
chi = np.where(perp <= RADIUS, CHI, 0.0).astype(np.float32)

gfac = (3 * np.cos(th) ** 2 - 1) / 6
analytic = CHI * gfac                                 # ppm, the exact answer

# ---------------------------------------------------------------- the field
D = dipole_kernel(chi.shape, vox, b0)
f_local = np.real(np.fft.ifftn(D * np.fft.fftn(chi))).astype(np.float32)

# a smooth background, as any real acquisition carries. Scaled to a few times
# the internal field so both are visible on one colour scale.
bg = (0.10 * (gx - N / 2) / N + 0.06 * (gy - N / 2) / N
      - 0.04 * ((gz - N / 2) / N) ** 2).astype(np.float32)
f_total = f_local + bg

# ------------------------------------------------- operator 1: spherical mean
H = smv_kernel(chi.shape, vox, SMV_R)
f_sharp = np.real(np.fft.ifftn((1.0 - H) * np.fft.fftn(f_total)))

# ------------------------------------------- operator 2: Laplacian unwrapping
# Wrap the phase the field would produce, then reconstruct it from its
# Laplacian. The harmonic part of the field has zero Laplacian and is therefore
# not represented in what the inversion sees.
GAMMA, B0T, TE = 42.577e6, 2.8941, 20e-3
phase = 2 * np.pi * GAMMA * B0T * 1e-6 * f_total * TE
wrapped = np.angle(np.exp(1j * phase))
lap = laplacian_eig(chi.shape, vox)
rhs = (np.cos(wrapped) * np.real(np.fft.ifftn(lap * np.fft.fftn(np.sin(wrapped))))
       - np.sin(wrapped) * np.real(np.fft.ifftn(lap * np.fft.fftn(np.cos(wrapped)))))
inv = np.zeros_like(lap)
nz = lap != 0
inv[nz] = 1.0 / lap[nz]
f_lap = np.real(np.fft.ifftn(inv * np.fft.fftn(rhs)))
f_lap = f_lap / (2 * np.pi * GAMMA * B0T * 1e-6 * TE)

# ------------------------------------------------- the method actually used
core = perp <= 0.45 * RADIUS
ann = (perp >= RADIUS + GAP) & (perp <= RADIUS + GAP + WIDTH)


def recover(field):
    return float(np.median(field[core]) - np.mean(field[ann])) / gfac


chi_ref = recover(f_total)      # local annulus reference -- the working method
chi_sharp = recover(f_sharp)
chi_lap = recover(f_lap)

print(f"analytic internal field   {analytic*1e3:8.2f} ppb")
print(f"simulated internal field  {np.median(f_local[core])*1e3:8.2f} ppb")
print(f"\n{'method':34s} {'chi (ppm)':>10s} {'of truth':>9s}")
print("-" * 56)
for nm, v in [("local annulus reference (used)", chi_ref),
              ("spherical-mean filter (V-SHARP)", chi_sharp),
              ("Laplacian unwrapping", chi_lap)]:
    print(f"{nm:34s} {v:10.4f} {100*v/CHI:8.1f}%")

# ------------------------------- the mechanism: the field is harmonic inside
lap_field = np.real(np.fft.ifftn(lap * np.fft.fftn(f_total)))
inside = perp <= 0.6 * RADIUS
shell = (perp > RADIUS - 1.5) & (perp < RADIUS + 1.5)
print(f"\nmean |laplacian of field|  inside the cylinder  "
      f"{np.abs(lap_field[inside]).mean():.3e}")
print(f"mean |laplacian of field|  at its boundary       "
      f"{np.abs(lap_field[shell]).mean():.3e}")

# how much of the interior contrast the SMV filter leaves, by kernel radius
radii = np.arange(2.0, 16.1, 1.0)
kept = []
true_step = float(np.median(f_local[core]) - np.mean(f_local[ann]))
for R_ in radii:
    Hr = smv_kernel(chi.shape, vox, float(R_))
    fr = np.real(np.fft.ifftn((1.0 - Hr) * np.fft.fftn(f_total)))
    kept.append(100 * float(np.median(fr[core]) - np.mean(fr[ann])) / true_step)

# ------------------------------------------------------------------- figure
BLUE, RED, ORANGE, GREY = "#123f8c", "#c0392b", "#d0802f", "#555555"
fig = plt.figure(figsize=(13.4, 8.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.30)

mid = N // 2
sl = np.s_[:, :, mid]

ax = fig.add_subplot(gs[0, 0])
ax.imshow(chi[sl].T, cmap="gray", origin="lower")
ax.set_title("(a)  Susceptibility", fontsize=11.5, loc="left")
ax.text(0.03, 0.94, f"$\\chi$ = {CHI} ppm\nr = {RADIUS} mm,  {THETA}° to B$_0$",
        transform=ax.transAxes, va="top", fontsize=9, color="w")
ax.set_xticks([]); ax.set_yticks([])

ax = fig.add_subplot(gs[0, 1])
im = ax.imshow(f_total[sl].T * 1e3, cmap="RdBu_r", origin="lower",
               vmin=-90, vmax=90)
ax.set_title("(b)  Total field  (local + background)", fontsize=11.5, loc="left")
ax.set_xticks([]); ax.set_yticks([])
plt.colorbar(im, ax=ax, fraction=0.046, label="ppb")

ax = fig.add_subplot(gs[0, 2])
v = np.percentile(np.abs(lap_field[sl]), 99.5)
im = ax.imshow(lap_field[sl].T, cmap="PuOr_r", origin="lower", vmin=-v, vmax=v)
ax.set_title("(c)  $\\nabla^2$(field) — zero inside", fontsize=11.5, loc="left")
ax.text(0.03, 0.94, "the interior field is harmonic:\nonly the wall survives",
        transform=ax.transAxes, va="top", fontsize=9, color="k")
ax.set_xticks([]); ax.set_yticks([])
plt.colorbar(im, ax=ax, fraction=0.046)

# profile perpendicular to the axis, through the centre
w = np.cross(u, [0, 0, 1.0]); w /= np.linalg.norm(w)
s = np.arange(-24, 24.5, 0.5)
pts = c[None, :] + s[:, None] * w[None, :]
idx = tuple(np.clip(np.round(pts[:, k]).astype(int), 0, N - 1) for k in range(3))

ax = fig.add_subplot(gs[1, :2])
ax.axhline(0, color="k", lw=0.7)
ax.axvspan(-RADIUS, RADIUS, color="#bbb", alpha=0.30, zorder=0)
ax.plot(s, (f_local[idx] - np.mean(f_local[idx][np.abs(s) > 14])) * 1e3, "-",
        color=GREY, lw=2.6, label="true local field")
ax.plot(s, (f_total[idx] - np.mean(f_total[idx][np.abs(s) > 14])) * 1e3, "-",
        color=BLUE, lw=1.8, label="local annulus reference (the method used)")
ax.plot(s, (f_sharp[idx] - np.mean(f_sharp[idx][np.abs(s) > 14])) * 1e3, "-",
        color=RED, lw=1.8,
        label=f"after the spherical-mean filter ({SMV_R:.0f} mm kernel)")
ax.annotate("tube interior", (0, analytic * 1e3 * 0.45), ha="center",
            fontsize=9, color="#333")
ax.set_xlabel("distance from the cylinder axis (mm)", fontsize=11)
ax.set_ylabel("field, referenced to the surround (ppb)", fontsize=11)
ax.set_title("(d)  What each operator leaves inside the cylinder",
             fontsize=11.5, loc="left")
ax.legend(fontsize=9, loc="lower right"); ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[1, 2])
ax.axhline(100, color="k", ls="--", lw=1.3, zorder=3)
ax.text(15.8, 102, "all of it", ha="right", fontsize=9)
ax.axvline(RADIUS, color="#888", ls=":", lw=1.4)
ax.text(RADIUS + 0.5, 12, "kernel radius =\nobject radius", fontsize=8.5,
        color="#666")
ax.plot(radii, kept, "o-", color=RED, lw=2, ms=5)
ax.set_xlabel("spherical-mean kernel radius (mm)", fontsize=11)
ax.set_ylabel("interior contrast retained (%)", fontsize=11)
ax.set_title("(e)  How much survives, by kernel scale", fontsize=11.5,
             loc="left")
ax.set_ylim(0, 118)
ax.grid(alpha=0.3)

fig.savefig(os.path.join(OUT, "fig2_harmonic_operators.png"), dpi=150,
            bbox_inches="tight")
print(f"\nwrote {os.path.join(OUT, 'fig2_harmonic_operators.png')}")
