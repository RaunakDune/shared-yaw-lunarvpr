#!/bin/bash
# Build a working tree beside the original studies.  sh tree.sh old|new     Nothing in the original directories is written.
set -e
W=~/galatea/horizon_study/focal_rerun; T=$W/$1; O=~/galatea/horizon_study
mkdir -p $T/dense $T/marginal $T/marginal_raw
for d in $O/*/; do b=$(basename $d); case $b in dense|marginal|focal_rerun|uncertain_motion) ;; *) [ -e $T/$b ] || ln -s $O/$b $T/$b;; esac; done
cp $O/dense/*.py $T/dense/; for f in $O/dense/*.so; do cp $f $T/dense/; done
for f in $O/dense/*.npz $O/dense/*.json $O/dense/*.sha256 $O/dense/*.npy; do b=$(basename $f); case $b in evidence1[567]*|ms1[567]*|tracks*|joint1*) ;; *) [ -e $f ] && [ ! -e $T/dense/$b ] && ln -s $f $T/dense/$b;; esac; done
cp $O/marginal/measure_pose.py $T/marginal/; echo $1 > $T/focal_tag; cp $W/measured_focal/patch.py $T/; (cd $T && python patch.py)
