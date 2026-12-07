"""
@file    catalogue_meta.py
         The web launcher's view of the catalogue: catalogue.json (each object's truth and simple derived
         numbers) and, per object, a PNG strip of its 8 epochs plus the difference image (mean supernova
         epoch minus mean template), asinh-stretched. Reads nothing but catalogue_inputs.py.
         Usage: python catalogue_meta.py <out dir> <count> <size> [<size> ...]
         Writes <out>/catalogue.json and <out>/previews/<size>/<n>.png
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""

import json
import os
import sys

import numpy as np
from PIL import Image

from catalogue_inputs import N_SN, N_TEMPLATE, PIX, ZP, draw_truth, make_inputs


def stretch(a, lo, hi):
    """asinh stretch of a to 0..255 between lo and hi."""
    s = np.arcsinh(np.clip((a - lo) / max(hi - lo, 1e-9), 0, None) * 10) / np.arcsinh(10)
    return (np.clip(s, 0, 1) * 255).astype(np.uint8)


def strip(data, tile):
    """8 epochs + difference image side by side, each tile x tile pixels, 2 px gaps."""
    n = data.shape[0]
    lo = np.percentile(data, 25)
    hi = np.percentile(data, 99.7)
    diff = data[N_TEMPLATE:].mean(0) - data[:N_TEMPLATE].mean(0)
    dlo, dhi = -0.2 * np.percentile(np.abs(diff), 99.9), np.percentile(diff, 99.9)
    tiles = [stretch(data[k], lo, hi) for k in range(n)] + [stretch(diff, dlo, dhi)]
    out = Image.new("L", ((tile + 2) * len(tiles) - 2, tile), 0)
    for k, t in enumerate(tiles):
        out.paste(Image.fromarray(t[::-1]).resize((tile, tile), Image.NEAREST), (k * (tile + 2), 0))
    return out


def main(out, count, sizes, counts):
    rows = []
    for i in range(count):
        t = draw_truth(i)
        for size in sizes:
            if i >= counts[size]:
                continue
            inputs, extra = make_inputs(t, size)
            d = os.path.join(out, "previews", str(size))
            os.makedirs(d, exist_ok=True)
            strip(inputs["data"], 48).save(os.path.join(d, f"{i}.png"), optimize=True)
        # peak signal to noise: the PSF-weighted flux over the noise in one image (Moffat n=3 effective area)
        rd = float(np.mean(t["seeing_rd_arcsec"]))
        fwhm = 2 * rd * np.sqrt(2 ** (1 / 3.0) - 1)
        area_px = 4 * np.pi * (fwhm / 2.355) ** 2 / PIX**2
        snr = max(t["sn"]["flux"]) / (t["noise"] * np.sqrt(area_px))
        t["derived"] = {"fwhm_arcsec": round(fwhm, 3), "peak_snr": round(float(snr), 1),
                        "mjd": [56000 + 3.0 * k for k in range(N_TEMPLATE + N_SN)],
                        "sn_epochs": list(range(N_TEMPLATE, N_TEMPLATE + N_SN)),
                        "mags": [round(ZP - 2.5 * np.log10(f), 3) for f in t["sn"]["flux"]]}
        rows.append(t)
    meta = {"zeropoint": ZP, "pixel_scale_arcsec": PIX, "n_template": N_TEMPLATE, "n_sn": N_SN, "sizes": sizes,
            "counts": {str(s): counts[s] for s in sizes},
            "note": "Synthetic cutouts rendered with novamac's forward model (make_synthetic_inputs with per-object "
                    "knobs). The host prior is novamac's random, untrained network until the trained checkpoint "
                    "is available, so host reconstructions are not physical; fluxes, positions and PSF are.",
            "objects": rows}
    with open(os.path.join(out, "catalogue.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"{count} objects, sizes {sizes} -> {out}")


if __name__ == "__main__":
    # a size may give fewer objects than the catalogue (the first n): 128:8
    spec = [a.split(":") for a in sys.argv[3:]]
    n = int(sys.argv[2])
    main(sys.argv[1], n, [int(a[0]) for a in spec], {int(a[0]): int(a[1]) if len(a) > 1 else n for a in spec})
