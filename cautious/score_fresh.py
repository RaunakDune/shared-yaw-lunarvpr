"""The frozen `cautious.py score fresh documents clean` stopped because sets on the way have the number -1 and a random seed cannot be negative. This runs the same frozen code with the seed of the absolute value. Nothing else differs.   python score_fresh.py"""
import csv,json,sys
import numpy as np
_r=np.random.default_rng;np.random.default_rng=lambda s=None:_r([abs(int(v)) for v in s] if isinstance(s,(list,tuple)) else s)
sys.argv=[sys.argv[0],'none']
import cautious as C
if __name__=='__main__':
    R=C.compare('fresh','documents','clean',json.loads((C.G2/'galatea2.json').read_text())['documents'],json.loads((C.H/'cautious.json').read_text())['documents'])
    with open(C.H/'data/cases_fresh_documents.csv','w',newline='') as f:o=csv.DictWriter(f,R[0]);o.writeheader();o.writerows(R)
    print('fresh documents',len(R),'rows')
