#!/bin/bash
# Real mare terrain models for statistics, one overlapping pair for map error, and LDEM 128 strips for distant relief
B=https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM
mkdir -p src; cd src
for s in APOLLO15_2 MRECRISIUM1 OCNSPRCLRM1 IMBRIUM1 FECNDITATS2 GRUITHMARE1 CHANGE3 BERESHEET1 CHANGE501; do ( [ $(stat -c %s NAC_DTM_$s.TIF 2>/dev/null || echo 0) -gt 100000 ] || curl -s -L -f --retry 3 --max-time 1500 -o NAC_DTM_$s.TIF $B/$s/NAC_DTM_$s.TIF || echo failed $s ) & done; wait
U=https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/ldem_128.img
for m in 8 17 22 32 45 -8 -21; do [ -s band$m.img ] || { r=$(( (90 - m) * 128 - 160 )); a=$(( r * 92160 )); curl -s -f --retry 3 --range $a-$(( a + 320 * 92160 - 1 )) -o band$m.img $U; }; ls -la band$m.img; done
ls -la; cmp band32.img ../../perspective/band32.img && echo band agrees with the archive; echo finished
