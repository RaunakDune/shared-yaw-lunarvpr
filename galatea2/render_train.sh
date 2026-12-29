#!/bin/bash
# training pairs on development ground.   bash render_train.sh FIRST_RUN LAST_RUN
H=$(cd $(dirname $0); pwd); cd ${DENSE:-$H/../dense}
for r in $(seq $1 $2); do for b in 701 702 703 704 705 706 711 712 713 721 722 723 724 725 726 731 732 733; do LITE=28 P=${P:-28} RUN=$r python $H/film_visits.py $H/train $b | tail -1; done; echo run $r done $(date +%H:%M); done
