"""
@file    workload_catalogue.py
         workload_novamac.py's run, on catalogue object NOVAMAC_OBJECT (catalogue_inputs.py) instead of the
         test suite's fixed scene: for replay.py, to record or capture the objects the web launcher offers.
         NOVAMAC_SIZE, NOVAMAC_PROD_NET, NOVAMAC_PROFILE and NOVAMAC_SAMPLE_SEED mean what they do there.
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import workload_novamac as base  # noqa: E402
from catalogue_inputs import draw_truth, make_inputs  # noqa: E402


def _fixtures():
    import tempfile
    tmp = tempfile.mkdtemp(prefix="novamac-cat-")
    base._state["tmp"] = tmp
    make = base.make_prod_prior if base.PROD else base.make_random_prior
    base._state["prior"] = make(os.path.join(tmp, "prior"), size=base.SIZE)
    base._state["inputs"], _ = make_inputs(draw_truth(int(os.environ.get("NOVAMAC_OBJECT", "0"))), base.SIZE)


def phases():
    return [("fixtures", _fixtures), ("construct", base._construct), ("sample", base._sample)]
