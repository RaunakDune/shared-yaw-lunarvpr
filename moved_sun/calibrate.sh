#!/bin/bash
# Training pairs, calibration ground under a turned Sun, networks, choice and numbers, in this order.   bash calibrate.sh pairs | ground | terrain | networks | cosines | choose | fit      one GPU
export STUDIES=${STUDIES:-$PWD/..}; export REVISIT=${REVISIT:-$STUDIES/revisit} HG=${HG:-$STUDIES/hidden_ground} FLAT=${FLAT:-$STUDIES/flat_sites} SUNDIR=${SUNDIR:-$STUDIES/sun_heading} POLE=${POLE:-$STUDIES/south_pole} GALATEA2=${GALATEA2:-$STUDIES/galatea2}
H=$PWD; V=${VENV:-python}; L="741 742 743 744 751 752 753"; PL=$STUDIES/polar_light; [ -f shift.py ] || cp $STUDIES/cautious/shift.py .
case $1 in
 pairs) bash pairs.sh 101 106;;
 ground) cd ${DENSE:-../dense}; for m in documents panorama; do for b in $L; do MODE=$m P=${P:-11} python $H/turned.py $GALATEA2 $H/data_$m $b; done; done;;
 terrain) mkdir -p data; cd $GALATEA2; bash relevel.sh $H/data_panorama $L; for m in documents panorama; do bash suns.sh $H/data_$m $L; $V -W ignore terrain_g2.py moved_$m $H/data_$m $L; mv data/terrain_moved_$m.npz $H/data/; done;;
 networks) FROM=$PL/s322.pt:1 SIDE=322 SEED=2 $V -W ignore train_ms.py P.pt 2200; FROM=$PL/s224.pt:1 SIDE=224 SEED=2 $V -W ignore train_ms.py Q.pt 3000;;
 cosines) for x in $(sed "s#PWD#$H#g; s#G2#$GALATEA2#g" networks.txt); do IFS=: read a w s <<< $x; for m in documents panorama; do for k in clean mix hard wreck; do SIDE=$s $V -W ignore shift.py $k $a $w $GALATEA2/data_$m calibrate_$m $L; SIDE=$s $V -W ignore shift.py $k $a $w $H/data_$m moved_$m $L; done; done; done;;
 choose) SHARE=25 $V -W ignore choose.py base A+C A+C+M+N; SHARE=25 $V -W ignore choose.py new P+Q A+C+P+Q; $V -W ignore choose.py share A+C P+Q A+C+P+Q; $V sum_choice.py;;
 fit) $V run.py numbers; $V -W ignore run.py fit suggested A+C+M+N; $V -W ignore run.py fit refitted A+C+P+Q;;
esac
echo done $*
