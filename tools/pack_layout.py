"""
@file    pack_layout.py
         layout.json for a catalogue pack: what the web launcher needs to read a result without the state
         (which position indices are the supernova's log fluxes, its offset, the PSF, the scene), the
         schedule the kernels were compiled for, and the default values of the settings a job may override.
         Every object of a pack shares this layout (same kernels, same state structure).
         Usage: python pack_layout.py <pack dir>     (reads objects/0, writes <pack dir>/layout.json)
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""

import json
import os
import sys

import numpy as np

# Host-side settings the JS loop reads that are safe to change per job (no kernel depends on them)
OVERRIDABLE = ["target_acceptance", "acceptance_tol", "initial_step_size", "initial_step_clip", "hold_step_factor",
               "step_up", "step_down", "step_up_warmup", "step_down_warmup"]


def main(pack):
    odir = os.path.join(pack, "objects", "0")
    st = json.load(open(os.path.join(odir, "state.json")))
    blob = open(os.path.join(odir, "state.bin"), "rb").read()
    A = {m["name"]: np.frombuffer(blob[m["offset"]:m["offset"] + m["nbytes"]], dtype=m["dtype"]).reshape(m["shape"])
         for m in st["arrays"]}
    s = st["loop_start"]["state"]
    cfg = st["loop_start"]["settings"]
    blocks = [{"name": b["name"], "idx": A[f"state_blocks.{k}.idx"].tolist()} for k, b in enumerate(s["blocks"])]
    lin = {k: A[f"state_lin.{k}"].tolist() for k in ("idx", "group", "image", "is_log", "source")}
    size = int(A["state_likelihood_args.data"].shape[-1])
    layout = {
        "size": size, "dim": int(s["dim"]), "chains": int(s["C"]), "n_scene": size * size,
        "is_template": A["state_likelihood_args.is_template"].astype(bool).tolist(),
        "blocks": blocks, "lin": lin,
        "schedule": {"total_steps": int(s["total"]), "chunks": int(s["n_chunks"]), "chunk_steps": int(cfg["chunk_steps"]),
                     "warmup_steps": int(cfg.get("warmup_steps", 0)), "anneal_steps": int(cfg["anneal_steps"]),
                     "hold_steps": int(cfg["hold_steps"]), "hold_start": int(s["hold_start"]),
                     "draws_from": int(s["draws_from"]), "save_every": int(cfg.get("save_every", 0)),
                     "t_start": float(s["t_start"])},
        "defaults": {k: cfg[k] for k in OVERRIDABLE if isinstance(cfg.get(k), (int, float))},
    }
    with open(os.path.join(pack, "layout.json"), "w") as fh:
        json.dump(layout, fh, indent=1)
    print(f"{pack}: size {size}, dim {layout['dim']}, {len(blocks)} blocks, defaults {sorted(layout['defaults'])}")


if __name__ == "__main__":
    main(sys.argv[1])
