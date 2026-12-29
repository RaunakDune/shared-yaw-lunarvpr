#!/bin/bash
# After the freeze.   bash test.sh ground | render | prepare GPU | terrain GPU a|b | images GPU a|b | film GPU | score GPU
export STUDIES=${STUDIES:-$PWD/..}; export REVISIT=${REVISIT:-$STUDIES/revisit} HG=${HG:-$STUDIES/hidden_ground} FLAT=${FLAT:-$STUDIES/flat_sites} SUNDIR=${SUNDIR:-$STUDIES/sun_heading} POLE=${POLE:-$STUDIES/south_pole} NEWFILM=${NEWFILM:-$STUDIES/new_film}
export GALATEA2=${GALATEA2:-$STUDIES/galatea2}; H=$PWD; W=$H/test; V=${VENV:-python}
A="961 962 963 964 965 966"; B="971 972 973 974 975 976"; C="991 992 993 994 995 996"; N="981 982 983 984 985 986"      # turned Sun: A, B, C with documentation photographs, A also with panoramas. Natural Suns: N
[ -f shift.py ] || cp $STUDIES/cautious/shift.py .
nets() { sed "s#PWD#$H#g; s#G2#$GALATEA2#g" networks.txt | grep "^[$1]:"; }
[ -n "$2" ] && export CUDA_VISIBLE_DEVICES=$2
case $1 in
 ground) mkdir -p $W/data; for f in ground.py film_visits.py props.py sky.py sky.json terrain_g2.py relevel.sh suns.sh; do cp $GALATEA2/$f $W/; done; cp blocks.json $W/; cd $W; for s in "$A" "$B" "$C" "$N"; do python ground.py $s & done; wait;;
 render) cd ${DENSE:-../dense}; export P=11; one() { MODE=$1 python $H/turned.py $W $W/turned_$1 $2; }; nat() { MODE=$1 python $W/film_visits.py $W/natural_$1 $2; }
   for i in 1 2 3 4 5 6; do for s in "$A" "$B" "$C"; do one documents $(cut -d' ' -f$i <<< $s) & done; wait; done
   for i in 1 2 3 4 5 6; do n=$(cut -d' ' -f$i <<< $N); nat documents $n & nat panorama $n & one panorama $(cut -d' ' -f$i <<< $A) & wait; done;;
 prepare) cd $W; bash relevel.sh turned_panorama $A; bash relevel.sh natural_panorama $N; bash suns.sh turned_documents $A $B $C; bash suns.sh turned_panorama $A; for m in documents panorama; do bash suns.sh natural_$m $N; done;;
 terrain) cd $W; t() { $V -W ignore terrain_g2.py "$@"; }; if [ $3 = a ]; then t t1_documents turned_documents $A $B; t turned_panorama turned_panorama $A; else t t2_documents turned_documents $C; t natural_documents natural_documents $N; t natural_panorama natural_panorama $N; fi;;
 images) q=ACM; [ $3 = b ] && q=PQN; for x in $(nets $q); do IFS=: read a w s <<< $x; see() { SIDE=$s $V -W ignore shift.py $1 $a $w $W/$2 $2 $3 | grep -v keys; }; for k in clean mix; do see $k turned_documents "$A $B $C"; done; see clean turned_panorama "$A"; for m in documents panorama; do see clean natural_$m "$N"; done; done;;
 film) for x in $(nets PQMN); do IFS=: read a w s <<< $x; (cd $GALATEA2; SIDE=$s $V -W ignore film_describe.py $a $w); (cd $STUDIES/cautious; NEWFILM=$PWD/fresh SIDE=$s $V -W ignore apollo_describe.py $a $w); done;;
 score) python join.py; r() { $V -W ignore run.py test "$@"; }; r turned documents clean mix; r turned panorama; for m in documents panorama; do r natural $m; r film $m; done; r fresh documents;;
esac
echo done $*
