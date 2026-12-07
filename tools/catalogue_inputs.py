"""
@file    catalogue_inputs.py
         A reproducible catalogue of synthetic supernovae for the web launcher: each object is novamac's own
         make_synthetic_inputs() scene with its knobs drawn per object (host brightness, size, shape; the
         supernova's offset, peak brightness and light-curve shape; seeing, noise, sky). The array shapes are
         the same for every object (8 epochs: 5 templates then 3 with the supernova), so every object runs on
         the same compiled kernels and only its data constants differ (pack.py --object).
         Object i is drawn from numpy's default_rng(CATALOGUE_SEED + i): the same object at every size.
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""

import numpy as np

from novamac.build_likelihood import build_likelihood

CATALOGUE_SEED = 20261207
N_TEMPLATE, N_SN = 5, 3
ZP = 27.5
PIX = 0.2628  # arcsec per pixel (LSST)


def draw_truth(i):
    """The catalogue's truth for object i: plain floats and lists, JSON-ready."""
    rng = np.random.default_rng(CATALOGUE_SEED + i)
    peak_mag = rng.uniform(21.5, 24.5)
    peak = 10 ** (-0.4 * (peak_mag - ZP))
    # three epochs three days apart: rising, near peak, or declining at first look
    phase = rng.choice(["rising", "peak", "declining"])
    shape = {"rising": [0.45, 0.85, 1.0], "peak": [0.8, 1.0, 0.75], "declining": [1.0, 0.7, 0.45]}[phase]
    shape = [s * rng.uniform(0.9, 1.1) for s in shape]
    sep = rng.uniform(0.25, 2.2)
    ang = rng.uniform(0, 2 * np.pi)
    seeing = rng.uniform(0.9, 1.5)  # Moffat scale radius, arcsec
    return {
        "index": i,
        "name": f"SYN-{i + 1:03d}",
        "host": {"amplitude": round(rng.uniform(25, 120), 3), "scale_arcsec": round(rng.uniform(0.6, 2.4), 3),
                 "axis_ratio": round(rng.uniform(0.4, 1.0), 3), "pa_deg": round(rng.uniform(0, 180), 2)},
        "sn": {"offset_arcsec": [round(sep * np.cos(ang), 4), round(sep * np.sin(ang), 4)],
               "separation_arcsec": round(sep, 4), "peak_mag": round(peak_mag, 3), "phase": str(phase),
               "flux": [round(peak * s, 4) for s in shape]},
        "seeing_rd_arcsec": [round(seeing * rng.uniform(0.93, 1.07), 4) for _ in range(N_TEMPLATE + N_SN)],
        "noise": round(rng.uniform(0.35, 1.1), 4),
        "residual_sky": round(rng.uniform(0.1, 0.5), 4),
        "data_seed": int(CATALOGUE_SEED + i),
    }


def make_inputs(truth, size):
    """Novamac keyword inputs (as make_synthetic_inputs returns them) and the noiseless images."""
    N = N_TEMPLATE + N_SN
    rng = np.random.default_rng(truth["data_seed"])
    is_template = np.array([True] * N_TEMPLATE + [False] * N_SN)
    r, c = np.mgrid[:size, :size]
    x = (c - (size - 1) / 2) * PIX
    y = (r - (size - 1) / 2) * PIX
    h = truth["host"]
    pa = np.deg2rad(h["pa_deg"])
    u = x * np.cos(pa) + y * np.sin(pa)
    v = (-x * np.sin(pa) + y * np.cos(pa)) / h["axis_ratio"]
    scene = h["amplitude"] * np.exp(-np.hypot(u, v) / h["scale_arcsec"]) + 1.0  # data units / arcsec^2
    ps_center = np.asarray(truth["sn"]["offset_arcsec"], dtype=float)[None, :]
    ps_flux = np.zeros((1, N))
    ps_flux[0, ~is_template] = truth["sn"]["flux"]
    crtan = rng.uniform(-0.1, 0.1, (N, 2))
    crpix = np.full((N, 2), (size - 1) / 2)
    CD = np.stack([np.diag([PIX, PIX])] * N)
    psf = dict(psf_n=np.full(N, 3.0), psf_Rd=np.asarray(truth["seeing_rd_arcsec"], dtype=float),
               psf_q=np.full(N, 0.95), psf_PA=np.zeros(N))
    args = dict(
        band="g", psf_upsample=1, Hp=9, Wp=9, pix_scale=PIX,
        data=np.zeros((N, size, size)), weight=np.ones((N, size, size)), mask=np.zeros((N, size, size), bool),
        is_template=is_template, crpix=crpix, crtan=crtan, crval=np.array([10.0, -30.0]), CD=CD,
        **psf, ps_center0=ps_center, ps_flux0=np.maximum(ps_flux, 1.0), sky_I0=np.zeros(N), pix_init=scene, var=None,
        scene_scale0=1.0, zp=ZP,
    )  # fmt: skip
    m = build_likelihood(**args)
    m.models.ps_batch_model_0.model.flux.allflux.value = np.maximum(ps_flux[0], 1.0)
    clean = np.asarray(m().flatten("data")).reshape(N, size, size)
    noise = truth["noise"]
    data = clean + truth["residual_sky"] + rng.normal(0, noise, clean.shape)
    weight = np.full(data.shape, 1 / noise**2)
    mask = np.zeros(data.shape, bool)
    mask[min(2, N - 1), 3:5, 3:5] = True  # a masked blob in one image, as in make_synthetic_inputs
    inputs = dict(
        data=data, weight=weight, mask=mask, is_template=is_template, crpix=crpix, crtan=crtan, crval=np.array([10.0, -30.0]),
        CD=CD, **psf, psf_shape=(9, 9), psf_upsample=1, zeropoint=ZP, ps_center=ps_center, band="g",
        scene_pixel_scale=PIX, mjd=56000 + np.arange(N) * 3.0, reference_flux=ps_flux[0],
    )  # fmt: skip
    return inputs, {"scene": scene, "clean": clean}
