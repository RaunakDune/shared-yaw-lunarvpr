#!/bin/bash
# Fresh ground in the six Artemis test regions, with the frozen programs of ../galatea2.   bash polar.sh ground | render MODE | prepare | terrain MODE | images
export STUDIES=${STUDIES:-$PWD/..}; export REVISIT=${REVISIT:-$STUDIES/revisit} HG=${HG:-$STUDIES/hidden_ground} FLAT=${FLAT:-$STUDIES/flat_sites} SUNDIR=${SUNDIR:-$STUDIES/sun_heading} POLE=${POLE:-$STUDIES/south_pole} NEWFILM=${NEWFILM:-$STUDIES/new_film}
G2=${GALATEA2:-$STUDIES/galatea2}; H=$PWD; W=$H/polar; L="951 952 953 954 955 956"; V=${VENV:-python}
case $1 in
 ground) mkdir -p $W/data; for f in ground.py film_visits.py props.py sky.py sky.json terrain_g2.py relevel.sh suns.sh; do cp $G2/$f $W/; done; cp blocks.json $W/; cd $W; python ground.py $L;;
 render) cd ${DENSE:-../dense}; for b in $L; do MODE=$2 P=${P:-11} python $W/film_visits.py $W/data_$2 $b; done;;
 prepare) cd $W; bash relevel.sh data_panorama $L; for m in documents panorama; do bash suns.sh data_$m $L; done;;
 terrain) cd $W; python -W ignore terrain_g2.py polar_$2 data_$2 $L; cp data/terrain_polar_$2.npz $H/data/;;
 images) for m in documents panorama; do for k in clean mix; do for n in A:$G2/galatea2_224.pt:224 C:$G2/galatea2_322.pt:322; do IFS=: read a w s <<< $n; SIDE=$s $V -W ignore shift.py $k $a $w $W/data_$m polar_$m $L; done; done; done;;
esac
echo done $*
