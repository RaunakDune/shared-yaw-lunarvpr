"""Writes published + a (tuned - published) as one file.   python mix_save.py OUT NAME A"""
import sys;OUT,N,A=sys.argv[1],sys.argv[2],float(sys.argv[3]);sys.argv=sys.argv[:1]
from nets_pl import *
b=Bank();b.mix(N if N in FILES else str(H/N),A);torch.save(b.net.tuned(),H/OUT);print(OUT,N,A)
