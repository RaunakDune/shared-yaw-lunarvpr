"""Dense learned correspondence of ../dense_learning with new skyline proposals and focal lengths. One GPU.  python dense_scores.py LEARNING_DIR TREE old|new"""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;TREE=Path(sys.argv[2]).resolve();TAG=sys.argv[3];os.chdir(sys.argv[1]);sys.path.insert(0,'.');sys.argv=sys.argv[:1]
s=Path('score.py').read_text(encoding='utf-8-sig').split("if __name__=='__main__':")[0]
for a,b in (("f'../marginal/input{m}.npz'","str(TREE/f'marginal/input{m}.npz')"),("np.savez_compressed(f'scores{m}.npz',**R)","np.savez_compressed(HERE/f'data/dense_{TAG}{m}.npz',**R)")):assert s.count(a)==1;s=s.replace(a,b)
exec(s)
for m in (15,16,17):
    score(m)
    if TAG=='old':
        a=np.load(HERE/f'data/dense_old{m}.npz');b=np.load(f'scores{m}.npz');print(m,'largest difference from the archive',max(float(abs(a[k].astype(float)-b[k]).max()) for k in ('raw','match','geometry','render')),flush=True)
