#!/bin/bash
# Cosines of the two networks of Galatea2 on changed photographs.   bash shift.sh develop|calibrate|test KIND...   one GPU
export GALATEA=${GALATEA:?} GALATEA2=${GALATEA2:-$PWD/../galatea2}; V=${VENV:-python}; S=$1; shift
case $S in develop) B="701 702 704 706 711 712 713";; calibrate) B="741 742 743 744 751 752 753";; test) B="921 922 923 924 925 926 931 932 933 934 935 936";; esac
for k in $*; do for m in ${ONLY:-documents panorama}; do for n in ${NETS:-A:$GALATEA2/galatea2_224.pt:224 C:$GALATEA2/galatea2_322.pt:322}; do IFS=: read a w s <<< $n; [ -s data/images_$a.${k}_${S}_$m.npz ] || SIDE=$s $V -W ignore shift.py $k $a $w $GALATEA2/data_$m ${S}_$m $B; done; done; done; echo finished $S $*
