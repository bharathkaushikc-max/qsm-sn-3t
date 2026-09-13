"""Identify what the marked regions actually are, from the data.

Two open questions: the user flagged that D and F might be swapped, and all three
marks sit at d2=56 where the earlier layer analysis put A/B/C rather than D/E/F.

R2* answers both without touching phase. Each tube has a distinct signature in
BOTH R2* (rises with [Gd]) and echo-1 magnitude (a T1 dose-response that PEAKS
near 0.25 mM, so it is non-monotonic and discriminates the high tubes from the
low ones). Using magnitude-only measurements to assign labels keeps the chi
calibration that follows independent.
"""
import json
import os

import numpy as np

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "gd")

# signatures measured earlier from the cylinder cores
REF = {  # tube: (R2* Hz, mean echo-1)
    "A": (0.39, 303), "B": (1.44, 539), "C": (3.44, 599),
    "D": (4.68, 1025), "E": (8.16, 746), "F": (16.64, 523),
}
GD = dict(A=0.0, B=0.05, C=0.125, D=0.25, E=0.5, F=1.0)


def main():
    marks = json.loads(open(os.path.join(OUT, "marks_v2.json")).read())["marks"]
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, tes = d["mag"], d["tes_ms"]
    sig = np.array([mag[:12, :12, :12, e].std() for e in range(mag.shape[3])])
    N = mag.shape[:3]
    ii, jj, kk = np.indices(N)

    print(f"{'label':>6} {'centre':>18} {'r':>5} {'n':>6} {'R2* Hz':>8} {'mean E1':>9}"
          f"  {'best match':>12} {'2nd':>10}")
    print("-" * 92)
    out = {}
    for L, m in marks.items():
        c = (m["d0"], m["d1"], m["d2"]); r = m["r"]
        roi = ((ii-c[0])**2 + (jj-c[1])**2 + (kk-c[2])**2) <= r**2
        S = np.stack([mag[:, :, :, e][roi] for e in range(8)], 1).astype(float)
        S = S[S.min(1) > 5*sig[0]]
        if S.shape[0] < 10:
            print(f"{L:>6}  too few voxels"); continue
        y = np.log(S); w = S**2/(sig**2)[None, :]; t = tes[None, :]
        Sw, Swx, Swy = w.sum(1), (w*t).sum(1), (w*y).sum(1)
        Swxx, Swxy = (w*t*t).sum(1), (w*t*y).sum(1)
        den = Sw*Swxx - Swx**2
        r2s = float(np.median(-np.where(np.abs(den) > 1e-12,
                    (Sw*Swxy-Swx*Swy)/np.where(den == 0, 1, den), 0)*1000))
        e1m = float(mag[:, :, :, 0][roi].mean())

        # score each candidate on both signatures, normalised
        sc = {}
        for k, (rr, ee) in REF.items():
            sc[k] = ((r2s-rr)/max(rr, 0.5))**2 + 0.35*((e1m-ee)/ee)**2
        rank = sorted(sc, key=sc.get)
        out[L] = dict(measured_r2s=r2s, measured_e1=e1m,
                      best=rank[0], second=rank[1],
                      score_best=sc[rank[0]], score_second=sc[rank[1]])
        print(f"{L:>6} ({c[0]:5.1f},{c[1]:5.1f},{c[2]:5.1f}) {r:>5.1f} {S.shape[0]:>6d} "
              f"{r2s:>8.2f} {e1m:>9.0f}  {rank[0]:>12} {rank[1]:>10}")

    print("\nreference signatures:")
    for k, (rr, ee) in REF.items():
        print(f"   {k}  [Gd] {GD[k]:5.3f}   R2* {rr:6.2f} Hz   E1 {ee:5.0f}")

    print("\nVERDICT")
    for L, v in out.items():
        agree = "AGREES with your label" if v["best"] == L else f"*** suggests {v['best']}, NOT {L} ***"
        conf = v["score_second"]/max(v["score_best"], 1e-6)
        print(f"  marked {L}: measured R2* {v['measured_r2s']:.2f} Hz -> {agree}"
              f"   (next-best {v['second']}, {conf:.1f}x worse)")
    json.dump(out, open(os.path.join(OUT, "mark_identity.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
