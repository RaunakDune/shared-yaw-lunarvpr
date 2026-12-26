"""Checks after the test. NumPy and SciPy. python audit.py"""
import csv,hashlib,itertools
from report import *
from scipy.spatial.transform import Rotation as Q
ROOT=HERE.parent
rows=lambda p:list(csv.DictReader(open(p)))
def turn(d,key,n):
    """Total turn of the shortest complete walk with the most matches, by exhaustive search over steps of one and two frames. Written apart from rings.py."""
    G={}
    for q in d[key]:
        i,j=int(q[0]),int(q[1]);M=Q.from_matrix(q[4:13].reshape(3,3))
        if q[2]<5:continue
        for a,b,R in ((i,j,M),(j,i,M.inv())):
            if (b-a)%n in (1,2):G.setdefault(a,{})[b]=(R,q[2])
    return G
def follow(G,nodes):
    R=Q.identity();y=0.
    for a,b in zip(nodes,nodes[1:]):S=G[a][b][0];v=S.as_matrix()[:,2];y+=np.degrees(np.arctan2(v[0],v[2]));R=R*S
    v=R.as_rotvec(degrees=True);return float(y),v
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
    F=(HERE/'freeze.sha256').read_text().splitlines();bad=[l for l in F if line(ROOT/l.split('  ')[1])!=l];assert not bad,bad[:3];print('frozen files unchanged',len(F))
    # the archived control at the archived focal length repeats the earlier study
    old={(r['block'],r['group']):r for r in rows(ROOT/'trajectory/test.csv') if r['method']=='old_dense'};x=[r for r in load(APOLLO,'nom') if r['method']=='soft_archived']
    same=[int(old[str(r['block']),str(r['group'])]['pred'])==r['pred'] for r in x];gap=max(abs(float(old[str(r['block']),str(r['group'])]['bits'])-r['bits']) for r in x);print('archived solver, same Apollo decisions',sum(same),'of',len(same),'largest difference in bits %.1e'%gap)
    # composition and blind sweeps
    y=load(SOUTH);u={(r['block'],r['arm'],r['group']) for r in y};assert len(u)==576 and len({(r['block'],r['station']) for r in y})==96 and {r['sun'] for r in y}=={.15,.45,.85}
    blind=[r for r in y if r['views']==0];assert all(r['tie'] and not r['hit'] for r in blind);odd=[r for r in y if r['tie'] and r['views']];print('polar sweeps',len(u),'without a skyline',len({(r['block'],r['arm'],r['group']) for r in blind}),'other ties',[(r['block'],r['group'],r['arm'],r['method']) for r in odd])
    dig=[a for m in SOUTH for j in range(8) for l in range(3) for a in np.load(DATA/f'obs{m}_{j}_{l}.npz')['digest']];assert len(set(map(str,dig)))==576;print('all rendered image streams distinct')
    # accuracy and log loss from the logits without report.summary
    P=rows(HERE/'predictions.csv');T={}
    for m,t in [(m,'') for m in SOUTH]+[(m,t) for m in APOLLO for t in ('nom','cal')]:
        d=np.load(DATA/f'scores{m}{t}.npz')
        for i,k in itertools.product(range(len(d['z'])),range(len(d['method']))):
            a,e=setting(str(d['method'][k]));z=d['z'][i,k]*a;s=int(d['station'][i]);T[str(m),t or 'exact',str(int(d['arm'][i])),str(int(d['group'][i])),str(d['method'][k])]=(np.flatnonzero(z>=z.max()-1e-9*max(1,abs(z.max()))).tolist()==[s],-np.log2((1-e)/np.exp(z-z[s]).sum()+e/len(z)))
    for r in P:h,b=T[r['block'],r['focal'],r['arm'],r['group'],r['method']];assert int(r['hit'])==h and abs(float(r['bits'])-b)<1e-6
    print('posteriors recomputed',len(P))
    # complete turns without rings.py
    R=rows(HERE/'rings.csv');E=[];D=[]
    for r in R:
        d=np.load(DATA/f'film{r["mission"]}.npz');i,n=int(r['panorama']),int(r['frames']);G={k:turn(d,f'cal_{k}{i}',n) for k in 'LN'}
        ok=lambda a,b:all(b in G[k].get(a,{}) for k in 'LN')
        best=None                       # cheapest walk by dynamic programming over positions on the unrolled turn
        for s in (0,1):
            C={s:(0.,[s])}
            for p in range(s+1,s+n+1):
                o=[(C[p-t][0]+1+10/min(G['L'][(p-t)%n][p%n][1],G['N'][(p-t)%n][p%n][1]),C[p-t][1]+[p]) for t in (1,2) if p-t in C and ok((p-t)%n,p%n)]
                if o:C[p]=min(o,key=lambda v:v[0])
            if s+n in C and (best is None or C[s+n][0]<best[0]):best=C[s+n]
        w=[p%n for p in best[1]];V={k:follow(G[k],w) for k in 'LN'}
        for k,c in (('L','rotation'),('N','offset')):
            s=np.sign(V[k][0]);D.append(abs(s*V[k][1][1]-float(r[f'cal_{c}'])));E.append((r['mission'],i,c,abs(V[k][0])-360,float(r[f'cal_{c}'])))
    print('complete turns',len(R),'largest difference from rings.csv %.3f deg'%max(D));g=np.array([abs(a[3]-a[4]) for a in E]);print('summed heading steps minus residual about the vertical, median size %.2f, largest %.2f deg'%(np.median(g),g.max()))
    v=np.array([abs(float(r['cal_rotation']))-abs(float(r['cal_offset'])) for r in R if int(r['mission'])<15]);k=np.argsort(np.argsort(abs(v)))+1;s=k[v>0].sum();m=min(s,k.sum()-s);c=sum(min(t:=sum(q for q,b in zip(k,B) if b),k.sum()-t)<=m for B in itertools.product((0,1),repeat=len(k)));print('new film, offset closer in',int((v>0).sum()),'of',len(v),'exact two-sided p %.4f'%(c/2**len(k)))
