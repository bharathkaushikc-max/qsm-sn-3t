"""Step 1 of the ESPIRiT reconstruction: read the TWIX header only.

The MID86 raw file is 12.6 GB against 19.6 GB of RAM, so nothing here loads
image data. The point is to establish the dimensions, the loop order and the
memory budget before committing to a reconstruction strategy.

Expected from the DICOM headers: 192x192x80 at 1 mm, 8 echoes, 32 channels,
PAT off (fully sampled). Readout is likely 384 with 2x oversampling.

Writes: results/gd/twix_header.json
"""
import json
import os

import mapvbvd

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

RAW = os.path.join(PROJECT_ROOT, "data", "raw", "meas_MID86_spgr_FID96915.dat")
OUT = os.path.join(PROJECT_ROOT, "results", "gd")


def main():
    print(f"opening {os.path.basename(RAW)} "
          f"({os.path.getsize(RAW)/1e9:.1f} GB) -- header scan only\n")
    twix = mapvbvd.mapVBVD(RAW, quiet=True)
    if isinstance(twix, (list, tuple)):
        print(f"{len(twix)} measurements in file; taking the last (the imaging scan)")
        twix = twix[-1]

    info = {}
    for name in ("image", "noise", "refscan", "phasecor"):
        blk = getattr(twix, name, None)
        if blk is None:
            continue
        try:
            dims, size = list(blk.sqzDims), [int(s) for s in blk.sqzSize]
        except Exception as e:
            print(f"  {name}: could not read dims ({e})")
            continue
        info[name] = dict(dims=dims, size=size)
        n = 1
        for s in size:
            n *= s
        print(f"  {name:9} {dict(zip(dims, size))}")
        print(f"  {'':9} {n:,} samples = {n*8/1e9:.2f} GB as complex64")

    hdr = twix.hdr
    def g(sect, key, default=None):
        try:
            return hdr[sect][key]
        except Exception:
            return default

    meta = dict(
        tes_ms=[g("MeasYaps", ("alTE", str(i)), None) for i in range(8)],
        os_removed_flag=bool(getattr(twix.image, "flagRemoveOS", False)),
        n_coils=info.get("image", {}).get("size", [None])[
            info.get("image", {}).get("dims", []).index("Cha")]
        if "Cha" in info.get("image", {}).get("dims", []) else None,
    )
    tes = [t / 1000.0 for t in meta["tes_ms"] if t]
    print(f"\n  TEs (ms): {tes}")
    print(f"  coils:    {meta['n_coils']}")

    json.dump(dict(blocks=info, tes_ms=tes, n_coils=meta["n_coils"]),
              open(os.path.join(OUT, "twix_header.json"), "w"), indent=2)
    print(f"\nwrote twix_header.json")

    img = info.get("image")
    if img:
        d = dict(zip(img["dims"], img["size"]))
        per_echo = 1
        for k, v in d.items():
            if k not in ("Eco",):
                per_echo *= v
        print(f"\nmemory plan: one echo, all coils = {per_echo*8/1e9:.2f} GB "
              f"complex64 -> process echo by echo, estimate sensitivities once")


if __name__ == "__main__":
    main()
