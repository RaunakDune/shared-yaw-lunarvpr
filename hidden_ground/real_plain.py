"""After the test: the photographs of real.py once more with every change of the program except the missing relief.  python real_plain.py ce3|ch3|apollo      writes data/plain_real_*.npz
Runs real.py unchanged but for the settings of the control 'plain' of test.sh, the list of methods and the name of the output."""
import sys
from pathlib import Path
f=Path(__file__).resolve().parent/'real.py';s=f.read_text()
for a,b in (("u={**H.W,**H.KZ}","u={**H.W,**H.KZ,'part':0.,'ks':(1.,),'zs':(0.,),'far':.566}"),("MS=('none','rise','new')","MS=('new',)"),('data/real_{MODE}','data/plain_real_{MODE}')):assert s.count(a)==1,a;s=s.replace(a,b)
exec(compile(s,str(f),'exec'),dict(__name__='__main__',__file__=str(f)))
