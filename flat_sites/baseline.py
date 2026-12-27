"""The filter and the soft solver of ../camera_offset, exactly as frozen there, on the panoramas of this study: six views, skylines at the listed coordinates.
   CAMERA_OFFSET=... MEASURED_FOCAL=... python baseline.py OUT REGION...      needs data/bank{region}.npz from bank.py"""
import os,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ARGS=sys.argv[1:];sys.argv=sys.argv[:1];sys.path.insert(0,str(Path(os.environ['MEASURED_FOCAL']).resolve()))
import score as SC
from multiprocessing import Pool
def rules():
    from importlib.util import spec_from_file_location,module_from_spec
    a=spec_from_file_location('co_report',Path(os.environ['CAMERA_OFFSET'])/'report.py');b=module_from_spec(a);a.loader.exec_module(b);return b.summary,b.setting
def go(i):SC.T.inputs=lambda *_:SC.JOBS[i][1];return SC.T.job((0,'x',0))
if __name__=='__main__':
    SC.RUN=SC.T.solver();J=[];tags=[]
    for reg in ARGS[1:]:
        bank=np.load(HERE/f'data/bank{reg}.npz')['bank'].astype('d')
        for arm in os.environ.get('ARMS','obs,gear').split(','):
            for j in range(len(bank)):
                f=HERE/f'data/{arm}{reg}_{j}.npz'
                if not f.exists():continue
                o=np.load(f);n=len(o['edge']);d=dict(lengths=[n],order=np.arange(n),edge=o['edge'],f_x=np.full(n,600.),x_L0=o['L'],x_N0=o['N'],x_g0=o['g']);J.append(({},SC.row(d,'x',0,np.array([0,n]),bank,j,SC.RUN,int(reg))));tags.append((int(reg),arm,j))
    SC.JOBS=J
    with Pool(int(os.environ.get('P','20'))) as p:x=p.map(go,range(len(J)),chunksize=1)
    k=list(x[0]['z']);np.savez_compressed(HERE/f'data/baseline_{ARGS[0]}.npz',z=np.array([[v['z'][n] for n in k] for v in x]),method=k,region=[t[0] for t in tags],arm=[t[1] for t in tags],site=[t[2] for t in tags],views=[v['views'] for v in x],setting_name=k,setting=[rules()[1](n) for n in k])
    summary,setting=rules()
    for arm in sorted({t[1] for t in tags}):
        print(arm,{n:'%d/%d %.2f'%(sum(r['hit'] for r in q),len(q),np.mean([r['bits'] for r in q])) for n in ('filter_off','soft_off','soft_sky','soft_archived','filter_none') for q in [[summary(v['z'][n],t[2],*setting(n)) for v,t in zip(x,tags) if t[1]==arm]]},flush=True)
