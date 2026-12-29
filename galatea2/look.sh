#!/bin/bash
# descriptors on development or calibration ground.   bash look.sh SET MODE NAME=WEIGHTS:SIDE...
S=$1; M=$2; shift 2; [ $S = develop ] && B="701 702 704 706 711 712 713" || B="741 742 743 744 751 752 753"
for x in "$@"; do n=${x%%=*}; r=${x#*=}; SIDE=${r#*:} ${VENV:-python} -W ignore describe.py ${n}_${S}_$M ${r%%:*} data_$M $B | tail -1; done
