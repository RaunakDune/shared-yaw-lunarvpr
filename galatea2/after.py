"""After the test, on Apollo film: which station the networks rank first without any factor or terrain, how many photographs pass the sky rule, and the weights.   python after.py NAME...      reads data/images_NAME_film_*.npz, writes after.txt
Score of a station as in ../revisit/pan_pub.py: the largest mean cosine of the new photographs, times their weights, to any old panorama there. Only stations with old panoramas take part."""
import sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;L=[]
def say(*a):s=' '.join(map(str,a));print(s);L.append(s)
for mode in ('panorama','documents'):
    t=np.load(H/f'data/terrain_film_{mode}.npz');K=sorted({'_'.join(k.split('_')[:2]) for k in t.files if '_' in k},key=lambda k:tuple(map(int,k.split('_'))));K=[k for k in K if (t[k+'_own']==int(k.split('_')[1])).any()];chance=sum(1/len(set(t[k+'_own'])) for k in K)
    for name in sys.argv[1:]:
        Z=[np.load(H/f'data/images_{n}_film_{mode}.npz') for n in name.split('+')];hit=0
        for k in K:
            c=np.nanmax(np.nan_to_num(np.mean([z[k+'_cosine'] for z in Z],0),nan=-9),2);w=np.mean([z[k+'_weight'] for z in Z],0);s=(c*w).mean(1);o=t[k+'_own'];b={p:s[o==p].max() for p in set(o)};hit+=max(b,key=b.get)==int(k.split('_')[1])
        say(f'{mode}: {name} ranks the right station first for {hit} of {len(K)}, chance {chance:.1f}')
t=np.load(H/'data/terrain_film_documents.npz');K=[k[:-6] for k in t.files if k.endswith('_plain')];p=[(abs(t[k+'_plain']).max((1,2,3,4))>0) for k in K];q=[(abs(t[k+'_sky']).max((1,2,3,4))>0) for k in K];say('documents: %d photographs, terrain evidence from %d before and %d after the sky rule'%(sum(map(len,p)),sum(x.sum() for x in p),sum(x.sum() for x in q)))
Z=[np.load(H/f'data/images_{n}_film_documents.npz') for n in 'AC'];w=np.concatenate([np.mean([z[k+'_weight'] for z in Z],0) for k in K]);s=np.concatenate(q);say('median weight of a photograph that passes the sky rule %.2f, of the others %.2f'%(np.median(w[s]),np.median(w[~s])));(H/'after.txt').write_text('\n'.join(L)+'\n')
