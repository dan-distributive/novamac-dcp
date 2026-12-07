"""
@file    workload_novamac.py
         novamac's synthetic posterior run (the test suite's FAST_SETTINGS on a random 16x16
         prior), split into phases for dep_trace.py. Plots are left out: they stay on the
         researcher's machine.
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""

import os
import sys
import tempfile

os.environ.setdefault("CASKADE_BACKEND", "jax")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "upstream", "novamac", "tests"))

import novamac  # noqa: E402,F401
from conftest import FAST_SETTINGS  # noqa: E402
from novamac import Novamac  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
from novamac.testing import make_random_prior, make_synthetic_inputs  # noqa: E402

SIZE = int(os.environ.get("NOVAMAC_SIZE", "16"))
# production-like net (sizes from novamac's own docstrings; the real checkpoint config is Connor's)
PROD = os.environ.get("NOVAMAC_PROD_NET") == "1"


def make_prod_prior(directory, size):
    """make_random_prior with a production-sized NCSN++ energy net."""
    from novamac.host_prior._net import NCSNppEnergy
    from novamac.host_prior._prior import LogFluxTransform
    from novamac.host_prior._support import NCSNppConfig
    d = Path(make_random_prior(directory, size=size))
    cfg = json.loads((d / "config.json").read_text())
    cfg["ncsnpp"].update({"nf": 32, "ch_mult": [1, 2, 4, 4], "num_blocks": 2, "attention": True})
    (d / "config.json").write_text(json.dumps(cfg, indent=1))
    net_cfg = NCSNppConfig.from_dict(cfg["ncsnpp"])
    net_cfg.check()
    sde = cfg["sde"]
    model = NCSNppEnergy(net_cfg, sigma_min=sde["sigma_min"], sigma_max=sde["sigma_max"], data_std=sde["data_std"],
                         input_offset=LogFluxTransform(softening=cfg["transform"]["softening"]).sky_level,
                         key=jax.random.key(0))
    n = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
    print(f"production-like prior: {n / 1e6:.2f} M parameters")
    eqx.tree_serialise_leaves(d / "model.eqx", model)
    eqx.tree_serialise_leaves(d / "ema.eqx", model)
    return d


_state = {}


def _fixtures():
    tmp = tempfile.mkdtemp(prefix="novamac-trace-")
    _state["tmp"] = tmp
    make = make_prod_prior if PROD else make_random_prior
    _state["prior"] = make(os.path.join(tmp, "prior"), size=SIZE)
    _state["inputs"], _ = make_synthetic_inputs(size=SIZE, seed=int(os.environ.get("NOVAMAC_SEED", "0")))


# NOVAMAC_PROFILE picks which sampler branches the run exercises (all at the 16 px test scale):
#   fast     the test suite's FAST_SETTINGS (no plateaus, corrector ramps, analytic Tweedie variance)
#   prod     novamac's own production defaults on a short schedule: plateaus, predictor-only ramps,
#            predictor noise 1, tabulated Tweedie variance
#   restart  fast + lagging-chain restarts forced on
#   switch   fast + the likelihood switched on at the anneal
#   table    fast + a measured (tabulated) Tweedie residual variance
PROFILES = {
    "fast": {**FAST_SETTINGS, "hold_steps": 32, "hold_adapt_chunks": 2},
    "prod": dict(num_chains=2, num_integration_steps=2, nuisance_integration_steps=2, chunk_steps=8,
                 warmup_steps=16, anneal_steps=40, plateau_steps=(8, 8, 8, 8), hold_steps=32,
                 hold_adapt_chunks=2, hold_settle_chunks=2, save_every=16, renoise_every=16,
                 prior_offset_sigmas=8, pflow_reference_steps=8, sigma_start=1.0, verbose=False),
    "restart": {**FAST_SETTINGS, "hold_steps": 32, "hold_adapt_chunks": 2, "restart_lagging_chains": True,
                "restart_loglik_gap": 1.0, "restart_chunks": 1, "restart_from_t": 1.0},
    "table": {**FAST_SETTINGS, "hold_steps": 32, "hold_adapt_chunks": 2, "tweedie_variance": "data",
              "tweedie_variance_sigmas": 4, "tweedie_variance_samples": 2, "tweedie_variance_steps": 8},
    "switch": {**FAST_SETTINGS, "hold_steps": 32, "hold_adapt_chunks": 2, "likelihood_t": "anneal"},
}


def _construct():
    settings = PROFILES[os.environ.get("NOVAMAC_PROFILE", "fast")]
    _state["nm"] = Novamac(prior=_state["prior"], out_dir=os.path.join(_state["tmp"], "out"), name="trace",
                           **settings, **_state["inputs"])


def _sample():
    seed = os.environ.get("NOVAMAC_SAMPLE_SEED")  # the sampler's RNG (novamac default 42)
    _state["nm"].sample(seed=None if seed is None else int(seed))


def phases():
    return [("fixtures", _fixtures), ("construct", _construct), ("sample", _sample)]
