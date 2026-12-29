#!/bin/bash
# After the freeze, apart from polar.sh.   bash test.sh fresh | lab | film | known | report      one GPU
export STUDIES=${STUDIES:-$PWD/..}; export REVISIT=${REVISIT:-$STUDIES/revisit}; G2=${GALATEA2:-$STUDIES/galatea2}; V=${VENV:-python}; N="A:$G2/galatea2_224.pt:224 C:$G2/galatea2_322.pt:322"
case $1 in
 fresh) for n in $N; do IFS=: read a w s <<< $n; NEWFILM=$PWD/fresh SIDE=$s $V -W ignore apollo_describe.py $a $w; done; python -W ignore cautious.py score fresh documents clean;;
 lab) for n in $N; do IFS=: read a w s <<< $n; SIDE=$s $V -W ignore lab.py describe $a $w; done; python -W ignore lab.py score;;
 film) for m in documents panorama; do python -W ignore cautious.py score film $m clean; done;;
 known) for m in documents panorama; do python -W ignore cautious.py score test $m clean mix; done;;
 report) for r in polar fresh lab film known; do python report.py $r > $r.txt; done;;
esac
echo done $*
