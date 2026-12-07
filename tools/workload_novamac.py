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
    _state["inputs"], _ = make_synthetic_inputs(size=SIZE)


def _construct():
    settings = {**FAST_SETTINGS, "hold_steps": 32, "hold_adapt_chunks": 2}
    _state["nm"] = Novamac(prior=_state["prior"], out_dir=os.path.join(_state["tmp"], "out"), name="trace",
                           **settings, **_state["inputs"])


def _sample():
    _state["nm"].sample()


def phases():
    return [("fixtures", _fixtures), ("construct", _construct), ("sample", _sample)]
