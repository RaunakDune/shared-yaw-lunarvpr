#!/bin/bash
# After the freeze.   bash test.sh ground | render | prepare | terrain PART | images | film | report      PART: a, b, c or d, one GPU each
export STUDIES=${STUDIES:-$PWD/..}; export REVISIT=${REVISIT:-$STUDIES/revisit} HG=${HG:-$STUDIES/hidden_ground} FLAT=${FLAT:-$STUDIES/flat_sites} SUNDIR=${SUNDIR:-$STUDIES/sun_heading} POLE=${POLE:-$STUDIES/south_pole} NEWFILM=${NEWFILM:-$STUDIES/new_film}
M="921 922 923 924 925 926"; L="931 932 933 934 935 936"; V=${VENV:-python}
case $1 in
 ground) for b in $M; do python ground.py $b & done; wait; python ground.py $L;;
 render) H=$PWD; cd ${DENSE:-../dense}; for m in documents panorama; do for b in $M $L; do MODE=$m P=${P:-11} python $H/film_visits.py $H/data_$m $b; done; done;;
 prepare) bash relevel.sh data_panorama $M $L; for m in documents panorama; do bash suns.sh data_$m $M $L; done;;
 terrain) m=documents; [ $2 = c -o $2 = d ] && m=panorama; b="$M"; [ $2 = b -o $2 = d ] && b="$L"; python -W ignore terrain_g2.py test_$2 data_$m $b;;
 images) python join.py test_documents test_a test_b; python join.py test_panorama test_c test_d; for m in documents panorama; do for n in $(cat networks.txt); do IFS=: read a w s <<< $n; SIDE=$s $V -W ignore describe.py ${a}_test_$m $w data_$m $M $L; done; done; python -W ignore galatea2.py test;;
 film) for m in documents panorama; do python -W ignore film_match.py $m; done; for n in $(cat networks.txt); do IFS=: read a w s <<< $n; SIDE=$s $V -W ignore film_describe.py $a $w; done; python -W ignore galatea2.py film;;
 report) python report.py test; python report.py film;;
esac
echo done $*
