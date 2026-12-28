#!/bin/bash
# After the freeze.   bash test.sh ground | render | prepare | a | b | film | report       a, b and film use one GPU each
export FLAT=${FLAT:-$PWD/../flat_sites} SUNDIR=${SUNDIR:-$PWD/../sun_heading} POLE=${POLE:-$PWD/../south_pole} HG=${HG:-$PWD/../hidden_ground} NEWFILM=${NEWFILM:-$PWD/../new_film}
M="901 902 903 904 905 906"; L="911 912 913 914 915 916"; A="901 902 903 911 912 913"; B="904 905 906 914 915 916"
W=$(python -c "import json;c=json.load(open('config.json'));a,b,s=c['view'];print(f'0:0:{a/c[\"inner\"]:.4f}:{b}:{s}')")
case $1 in
 ground) for b in $M; do python ground.py $b & done; wait; python ground.py $L;;
 render) H=$PWD; cd ${DENSE:-../dense}; for b in $M $L; do P=${P:-26} python $H/visits.py $H/data $b; done;;
 prepare) P=24 bash prep.sh data $M $L; python -W ignore facts.py test data $M $L; TUNED=salad_ft2.pt ${VENV:-python} -W ignore globals.py testft data $M $L; ${VENV:-python} -W ignore globals.py testpub data $M $L;;
 a|b) [ $1 = a ] && S=$A || S=$B; GROUND=0 DESC=testft VIEWS=six,three PAR=$W python -W ignore both.py test_$1 data - $S;;
 film) TUNED=salad_ft2.pt ${VENV:-python} -W ignore film_cos.py; python -W ignore film_both.py ${2:-0} ${3:-1};;
 report) rm -f test.csv test_paired.csv position.csv; python report.py six six test testft testpub test_a test_b; python report.py three three test testft testpub test_a test_b; python film_report.py ${2:-1};;
esac
echo done $1
