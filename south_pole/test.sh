#!/bin/bash
# After the freeze, on two GPUs. Polar scenes must have been rendered with polar.py and mare scenes with marescenes.py (run from the original dense/ tools).
export FLAT=${FLAT:-$PWD/../flat_sites} SUNDIR=${SUNDIR:-$PWD/../sun_heading} CAMERA_OFFSET=${CAMERA_OFFSET:-$PWD/../camera_offset} MEASURED_FOCAL=${MEASURED_FOCAL:-$PWD/../measured_focal}
export NET=new STEP=8 VIEWS=all,six
A="601 602 603 604 605 606"; B="611 612 613 614 615 616"; T="51 52 53 54 55 56"
case $1 in
 prepare) export CUDA_VISIBLE_DEVICES=1
  (cd ../flat_sites; P=20 python relevel.py ../south_pole/data 'obs6*'; P=20 python relevel.py ../south_pole/mare 'obs5*') | tail -n 2
  (cd ../sun_heading; python -W ignore sunnet.py sweeps ../south_pole/data $A $B | cut -c1-600; python -W ignore sunnet.py sweeps ../south_pole/mare $T | cut -c1-600); for f in data/sun6*.npz; do mv $f data/old${f#data/sun}; done
  python -W ignore net.py sweeps data new $A $B | cut -c1-600; python -W ignore net.py sweeps mare new $T | cut -c1-600;;
 polar1) CUDA_VISIBLE_DEVICES=1 LINKS=clean,sparse METHODS=geo,geosun,lit,full,nobend,true python run.py test1 $A;;
 polar2) CUDA_VISIBLE_DEVICES=2 LINKS=clean,sparse METHODS=geo,geosun,lit,full,nobend,true python run.py test2 $B;;
 rest) export CUDA_VISIBLE_DEVICES=1; python soft.py test $A $B
  for b in 1 0; do MARE=mare BENT=$b LINKS=full,sparse python mare.py mare$b $T; done;;
 ce3) export CUDA_VISIBLE_DEVICES=2; (cd ../sun_heading; python -W ignore ../south_pole/oldnet.py ../south_pole/data/ce3 old_ ../south_pole/data/ce3/ce3_*.npz); mkdir -p data/film; python -W ignore net.py images data/ce3 data/ce3/ce3_*.npz; python ce3score.py;;
 replay) export CUDA_VISIBLE_DEVICES=2; python -W ignore net.py images data/film ../sun_heading/film/image_*.npz ../sun_heading/film/eva2_*.npz; python replay.py;;
esac
echo done $1
