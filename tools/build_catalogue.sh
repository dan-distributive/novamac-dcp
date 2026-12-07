#!/bin/bash
# @file    build_catalogue.sh
#          Builds the web launcher's catalogue on a Linux box (CPU JAX is enough): for each size, two full
#          recorded runs (objects 0 and 1) give the shared kernel pack and the data-constant recipes; every
#          other object then needs only its setup state (REPLAY_STOP=1) and pack.py --object. Then the
#          previews and catalogue.json. The prior is the production-sized random net (NOVAMAC_PROD_NET=1).
#          Usage: N=24 SIZES="32 128" bash tools/build_catalogue.sh      (writes catalogue/)
# @author  Dan Desjardins, with Claude
#          Rerunnable: finished recordings, bindings and objects are skipped.
# @date    2026-12-07
set -u
cd ~/novamac-dcp
N=${N:-24}
SIZES=${SIZES:-"32 128"}
PAR=${PAR:-4}
PY=../.venv/bin/python
export PATH=~/node/bin:$PATH
mkdir -p catalogue logs
export REPLAY_AT=search NOVAMAC_PROFILE=fast NOVAMAC_PROD_NET=1 CASKADE_BACKEND=jax

for SIZE in $SIZES; do
  export NOVAMAC_SIZE=$SIZE
  P=catalogue/pack-$SIZE
  # two full recordings in parallel: the pack's kernels and which constants are per-object data
  # js/replay.js then writes binding.json (which recorded kernel each logical call uses), which pack.py reads
  for i in 0 1; do
    r=kernels/cat-$SIZE-rec$i
    [ -f $P/objects/$i/state.json ] && continue
    (
      [ -f $r/replay.json ] || (cd tools && NOVAMAC_OBJECT=$i $PY replay.py workload_catalogue.py ../$r > ../logs/rec-$SIZE-$i.log 2>&1)
      [ -f $r/binding.json ] || (cd js && node replay.js ../$r > ../logs/bind-$SIZE-$i.log 2>&1)
    ) &
  done
  wait
  [ -f $P/objects/1/state.json ] || (cd tools && $PY pack.py ../$P ../kernels/cat-$SIZE-rec0 ../kernels/cat-$SIZE-rec1 > ../logs/pack-$SIZE.log 2>&1) \
    || { echo "pack $SIZE FAILED"; tail -5 logs/pack-$SIZE.log; continue; }
  echo "pack $SIZE: $(tail -1 logs/pack-$SIZE.log)"
  # the rest: setup state only, PAR at a time
  for i in $(seq 2 $((N - 1))); do
    [ -f $P/objects/$i/state.json ] && continue
    (
      d=kernels/cat-$SIZE-cap$i
      rm -rf $d
      (cd tools && REPLAY_STOP=1 NOVAMAC_OBJECT=$i $PY replay.py workload_catalogue.py ../$d > ../logs/cap-$SIZE-$i.log 2>&1) \
        && (cd tools && $PY pack.py --object ../$P $i ../$d >> ../logs/cap-$SIZE-$i.log 2>&1) \
        && rm -rf $d || echo "object $i ($SIZE px) FAILED"
    ) &
    while [ "$(jobs -r | wc -l)" -ge "$PAR" ]; do sleep 2; done
  done
  wait
  echo "size $SIZE: $(ls $P/objects | wc -l) objects"
  (cd tools && $PY pack_layout.py ../$P)
done
(cd tools && $PY catalogue_meta.py ../catalogue $N $SIZES > ../logs/meta.log 2>&1) && tail -1 logs/meta.log
echo CATALOGUE-DONE
