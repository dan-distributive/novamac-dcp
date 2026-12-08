#!/bin/bash
# @file    seeds.sh
#          Per-seed parity on the T4: for each (data seed, sampler seed), record Python's full run, check the
#          orchestration by replay, then run the whole sample on jax-js WebGPU and compare the final state.
#          Usage: SIZE=32 DEVS='webgpu wasm' [TAG=x] bash tools/seeds.sh 1 2 3 ...   (writes notes/seeds-<size>[-x].txt)
# @author  Dan Desjardins, with Claude
# @date    2026-12-07
cd ~/novamac-dcp
SIZE=${SIZE:-32}
DEVS=${DEVS:-webgpu}
OUT=notes/seeds-$SIZE${TAG:+-$TAG}.txt
export DAWN_NODE=$HOME/dawn/node_modules/webgpu ACCURATE_MATH=1
for s in "$@"; do
  d=kernels/seed-$SIZE-$s${TAG:+-$TAG}
  rm -rf $d
  start=$(date +%s)
  (cd tools && REPLAY_AT=search NOVAMAC_PROFILE=fast NOVAMAC_SIZE=$SIZE NOVAMAC_SEED=$s NOVAMAC_SAMPLE_SEED=$s \
    ../.venv/bin/python replay.py workload_novamac.py ../$d > ../$d.python.log 2>&1) || { echo "seed $s: python FAILED" >> $OUT; continue; }
  py=$(( $(date +%s) - start ))
  (cd js && node --max-old-space-size=12000 replay.js ../$d > ../$d.replay.log 2>&1) || { echo "seed $s: replay FAILED" >> $OUT; continue; }
  for dev in $DEVS; do
    log=$d.live-$dev.log
    (cd js && /usr/bin/time -v node --max-old-space-size=12000 live.js ../$d $dev --segment > ../$log 2>&1) || { echo "seed $s: live $dev FAILED" >> $OUT; continue; }
    echo "seed $s ($SIZE px): python ${py}s | $(grep '^replay:' $d.replay.log) | $(grep '^chunk loop' $log) | $(grep '^final log density' $log) | $(grep '^final positions' $log) | rss $(grep 'Maximum resident' $log | awk '{print $NF}') kB" >> $OUT
  done
  rm -rf $d/arrays.bin   # keep disk use down; logs and live-webgpu.json stay
done
echo SEEDS-DONE >> $OUT
