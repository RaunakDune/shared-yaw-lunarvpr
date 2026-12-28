#!/bin/bash
# skylines and Sun of the later visits, with the frozen programs.   bash prep.sh DATA BLOCK...
D=$(realpath $1); shift; G=${CUDA_VISIBLE_DEVICES:-1}
for b in "$@"; do (cd $FLAT; P=${P:-8} python relevel.py $D/query "obs${b}_*") | tail -n 1; done
cd $POLE; CUDA_VISIBLE_DEVICES=$G python -W ignore net.py sweeps $D/query net "$@" | cut -c1-600
