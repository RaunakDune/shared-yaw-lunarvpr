#!/bin/bash
# After the freeze.   bash test.sh render      then on two GPUs:  bash test.sh prepare | low1 | low2 | stand | real | surveyor | control
export FLAT=${FLAT:-$PWD/../flat_sites} SUNDIR=${SUNDIR:-$PWD/../sun_heading} POLE=${POLE:-$PWD/../south_pole} CAMERA_OFFSET=${CAMERA_OFFSET:-$PWD/../camera_offset} MEASURED_FOCAL=${MEASURED_FOCAL:-$PWD/../measured_focal}
M="801 802 803 804 805 806"; L="811 812 813 814 815 816"; A="801 802 803 811 812 813"; B="804 805 806 814 815 816"; PLAIN="part=0 ks=1 zs=0 far=.566"; ALL=old,oldnone,none,rise,new,true
case $1 in
 render) for b in $M; do python ground.py $b & done; python ground.py $L; wait; H=$PWD; cd ${DENSE:-../dense}      # the original dense/ tools
  (for b in $M $L; do P=11 python $H/rover.py turn $H/data/turn $b; done) & (for b in $A; do P=9 python $H/rover.py drive $H/data/drive $b; done) & (for b in $B; do P=9 python $H/rover.py drive $H/data/drive $b; done) & wait
  mkdir -p $H/data/stand; for b in $L; do P=22 python $H/rover.py stand $H/data/stand $b; done;;
 prepare) export CUDA_VISIBLE_DEVICES=1; H=$PWD; (cd $FLAT; P=24 python relevel.py $H/data/turn 'obs8*'; P=24 python relevel.py $H/data/stand 'obs8*') | tail -n 2
  (cd $POLE; python -W ignore net.py sweeps $H/data/turn net $M $L; python -W ignore net.py sweeps $H/data/drive net $M $L; python -W ignore net.py sweeps $H/data/stand net $L) | cut -c1-600; P=24 python soft.py test $M $L;;
 low1|low2) if [ $1 = low1 ]; then S=$A; export CUDA_VISIBLE_DEVICES=1; else S=$B; export CUDA_VISIBLE_DEVICES=2; fi
  METHODS=$ALL python run.py test_drive_$1 drive $S; METHODS=new python run.py test_drive_plain_$1 drive $S $PLAIN; BENT=50 METHODS=old,rise,new python run.py bent_drive_$1 drive $S
  LINKS=sparse VIEWS=six,all METHODS=$ALL python run.py test_turn_$1 turn $S; LINKS=sparse VIEWS=six,all METHODS=new python run.py test_turn_plain_$1 turn $S $PLAIN; LINKS=clean VIEWS=six METHODS=old,new python run.py test_turn_found_$1 turn $S;;
 stand) export CUDA_VISIBLE_DEVICES=1; LINKS=sparse VIEWS=six,all METHODS=old,new python run.py test_stand stand $L;;
 real) export CUDA_VISIBLE_DEVICES=2; for k in ce3 ch3 apollo; do python real.py $k; done;;
 control) export CUDA_VISIBLE_DEVICES=${G:-1}; for c in swap flip; do CONTROL=$c METHODS=old,new python run.py control_${c}_drive drive 801 802 811; done;;
 surveyor) export CUDA_VISIBLE_DEVICES=1; python surveyor.py;;
esac
echo done $1
