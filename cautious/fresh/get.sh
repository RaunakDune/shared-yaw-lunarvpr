#!/bin/bash
# Small scans of the wanted photographs from the March to the Moon archive of Arizona State University; those on disk already are linked.   bash get.sh wanted.txt
one(){ f=$1; o=raw_small/$f.png; [ -s $o ] && exit 0; for d in ../new_film/raw_small ~/apollo_bench/raw_small; do [ -s $d/$f.png ] && ln -s $(readlink -f $d/$f.png) $o && exit 0; done
m=$(echo $f | cut -d- -f1); for i in 1 2 3; do curl -s -L --max-time 120 -A "Mozilla/5.0" -o $o.part -w "%{http_code}" "https://tothemoon.im-ldi.com/data_a70/$m/extra/$f.small.png" | grep -q 200 && file $o.part | grep -q PNG && mv $o.part $o && echo ok $f && exit 0; sleep 3; done; rm -f $o.part; echo FAIL $f; }
export -f one; xargs -P 4 -I{} bash -c "one {}" < $1; echo finished
