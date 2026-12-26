"""Cache view-score lattices. python cache.py SIMDIR OUTDIR BLOCK..."""
from model import *
from multiprocessing import Pool
def one(a):
    m,arm,i,src,dst=a;bank,rows=simulated(m,arm,src);r=rows[i];pr,f=scores(bank,r)
    np.savez(dst/f'{m}_{arm}_{i}.npz',pr=pr,f=f);return r['V'].sum()
if __name__=='__main__':
    src,dst=Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve();dst.mkdir(exist_ok=True)
    jobs=[(int(m),arm,i,src,dst) for m in sys.argv[3:] for arm in (0,1) for i in range(8*np.load(src/f'pose{m}.npz')['P'].shape[1])]
    with Pool(int(os.environ.get('P','24'))) as p:v=p.map(one,jobs,chunksize=2)
    print(len(jobs),'sweeps',sum(v),'views; sweeps without a usable view',sum(x==0 for x in v))
