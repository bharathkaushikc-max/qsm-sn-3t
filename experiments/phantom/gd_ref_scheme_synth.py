"""Which reference scheme is correct? Decide it on synthetic data with known chi.

Measuring the real phantom two ways gave two answers: a tight ring just outside
a small centre patch recovers tube F to +6%, while a complete annulus placed
outside the marked wall gives +106% -- a clean factor of two on both E and F.
Exactly one of those can be right, and the phantom cannot arbitrate because its
true chi is only known through the very relation under test.

So: build a cylinder of KNOWN susceptibility at the measured tube angle, in a
uniform background, run the forward dipole model, and apply both schemes. The
analytic internal field of an infinite cylinder is

    dB/B0 = dchi * (3cos^2(theta) - 1) / 6

which is also the built-in check that the forward model is right.

No noise and no background structure here on purpose: this isolates the
GEOMETRY of the reference, which is the thing in dispute.
"""
import numpy as np

N = (160, 160, 160)
VOX = 1.0
CHI = 0.34            # ppm, tube F
RADIUS = 6.2          # mm, as marked
THETA = 37.3          # deg to B0, tube F as measured
B0_DIR = np.array([1.0, 0.0, 0.0])

CORE_FRAC, GAP, WIDTH, LEN = 0.45, 2.0, 3.0, 16.0
SMALL_R = 4.45        # the old small centre patch for tube F


def dipole_field(chi, b0):
    """Forward model: f = IFFT( D(k) FFT(chi) ), D = 1/3 - (k.b)^2/|k|^2."""
    k = [np.fft.fftfreq(n, d=VOX) for n in chi.shape]
    KX, KY, KZ = np.meshgrid(*k, indexing="ij")
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    KB = KX * b0[0] + KY * b0[1] + KZ * b0[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        D = 1.0 / 3.0 - (KB ** 2) / K2
    D[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(D * np.fft.fftn(chi)))


def main():
    th = np.radians(THETA)
    # axis at THETA to B0, lying in the x-y plane
    u = np.array([np.cos(th), np.sin(th), 0.0])
    gfac = (3 * np.cos(th) ** 2 - 1) / 6
    print(f"cylinder: chi {CHI} ppm, radius {RADIUS} mm, theta {THETA} deg")
    print(f"gfac = (3cos^2-1)/6 = {gfac:+.4f}")
    print(f"ANALYTIC internal field = {1e3*CHI*gfac:+.2f} ppb\n")

    c = np.array(N, dtype=float) / 2
    ii, jj, kk = np.indices(N)
    dv = np.stack([ii - c[0], jj - c[1], kk - c[2]], -1).astype(np.float32)
    t = dv @ u
    perp = np.sqrt(np.maximum((dv ** 2).sum(-1) - t ** 2, 0))

    # long cylinder: spans the volume, so it is effectively infinite
    chi = np.where(perp <= RADIUS, CHI, 0.0).astype(np.float32)
    f = dipole_field(chi, B0_DIR)

    inlen = np.abs(t) <= LEN / 2
    core_small = (perp <= SMALL_R) & inlen
    core_wall = (perp <= CORE_FRAC * RADIUS) & inlen

    sim_internal = float(np.median(f[perp <= 0.4 * RADIUS]))
    print(f"simulated internal field   = {1e3*sim_internal:+.2f} ppb   "
          f"({100*sim_internal/(CHI*gfac):.1f}% of analytic) "
          f"-> forward model {'OK' if abs(sim_internal/(CHI*gfac)-1) < 0.05 else 'SUSPECT'}\n")

    print(f"{'scheme':<44} {'ref band':>12} {'dfield ppb':>11} {'chi':>9} {'err':>8}")
    print("-" * 90)

    schemes = [
        ("tight ring outside a small patch (old)",
         core_small, (SMALL_R + 2, SMALL_R + 5)),
        ("annulus outside the marked wall (new)",
         core_wall, (RADIUS + GAP, RADIUS + GAP + WIDTH)),
        ("annulus at 2x the radius",
         core_wall, (2 * RADIUS, 2 * RADIUS + WIDTH)),
        ("annulus at 3x the radius",
         core_wall, (3 * RADIUS, 3 * RADIUS + WIDTH)),
        ("far field (25-30 mm)",
         core_wall, (25.0, 30.0)),
    ]
    for name, core, (lo, hi) in schemes:
        ann = (perp >= lo) & (perp <= hi) & inlen
        df = float(np.median(f[core]) - np.mean(f[ann]))
        chi_m = df / gfac
        err = (chi_m - CHI) / CHI * 100
        print(f"{name:<44} {f'{lo:.1f}-{hi:.1f}':>12} {1e3*df:>11.2f} "
              f"{chi_m:>9.4f} {err:>+7.1f}%")

    # is the external field really cancelling azimuthally?
    print(f"\nazimuthal mean of the EXTERNAL field vs distance "
          f"(should tend to 0 if cos(2phi) cancels):")
    for lo in (RADIUS + 2, RADIUS + 5, 2 * RADIUS, 3 * RADIUS, 25.0):
        sh = (perp >= lo) & (perp <= lo + 1.0) & inlen
        print(f"  rho {lo:5.1f}-{lo+1:5.1f} mm: mean {1e3*np.mean(f[sh]):+8.3f} ppb, "
              f"SD {1e3*np.std(f[sh]):7.3f} ppb, n {sh.sum()}")


if __name__ == "__main__":
    main()
