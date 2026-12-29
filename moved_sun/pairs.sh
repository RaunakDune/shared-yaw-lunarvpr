#!/bin/bash
# training pairs under a moved Sun on development ground.   bash pairs.sh FIRST_RUN LAST_RUN
H=$PWD; cd ../dense
for r in $(seq $1 $2); do for b in 701 702 703 704 705 706 711 712 713 721 722 723 724 725 726 731 732 733; do LITE=28 P=${P:-28} RUN=$r python $H/turned.py $GALATEA2 $H/train $b | tail -1; done; echo run $r done $(date +%H:%M); done
