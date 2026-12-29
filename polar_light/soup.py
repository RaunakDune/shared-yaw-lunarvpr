"""Mean of two sets of tuned weights.   python soup.py OUT NAME NAME [share of the second]"""
import sys,torch
from pathlib import Path
A=sys.argv[1:];sys.argv=sys.argv[:1]
from nets_pl import state,FILES,H
s=float(A[3]) if len(A)>3 else .5;a,b=(state(n if n in FILES else str(H/n)) for n in A[1:3]);torch.save({k:(1-s)*a[k].cpu()+s*b[k].cpu() for k in a},H/A[0]);print(*A,s)
