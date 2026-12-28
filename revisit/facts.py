"""Azimuths, groups and Sun headings of the new photographs, without any map.   python facts.py OUT DATA BLOCK...      LINKS=sparse|single       writes data/facts_OUT.npz"""
import sys,os
sys.argv=[sys.argv[0]]+sys.argv[1:];__file__=os.path.abspath(__file__).replace('facts.py','both.py');exec(compile(open(__file__).read().split("\nif __name__=='__main__':")[0],'both','exec'))
if __name__=='__main__':
    OUT,DATA,bl=ARG[0],Path(ARG[1]).resolve(),ARG[2:];D=DATA/'query';links=os.environ.get('LINKS','sparse');q=H.settings(True);q.update(H.QX);bb,w=bends(dict(H.pol.S,**H.SUNNEW,**H.SX));lw=torch.as_tensor(np.log(w),dtype=torch.float32,device=dev);rows=[]
    for b in bl:
        for j in range(len(np.load(D/f'sites{b}.npz')['sites'])):
            o=dict(np.load(D/f'obs{b}_{j}.npz'));z=np.load(D/f'net{b}_{j}.npz')['logp'];R,g=o['R_clean'],np.asarray(o['group_clean']);g=np.asarray(H.sparse(g,b,j)) if links=='sparse' else g
            if links=='single':g=np.arange(len(g));R=np.repeat(np.eye(3)[None],len(g),0)
            W_,(y,m,vis,ax)=attitudes(o['edge'],600.,R,g,q);n=len(g);pr=sunlight(torch.as_tensor(z,dtype=torch.float32,device=dev),ax,np.arange(n),float(o['sun'][0]),H.pol.S|H.SUNNEW|H.SX,bb)          # one table for every photograph and bend
            t=np.full((24,len(w),180),0.,'f4')
            for i in range(n):t[i]=pr[i][:,::4].cpu().numpy()
            f=lambda x:np.r_[x,np.full(24-n,-1)];rows.append((int(b),j,n,f(np.rad2deg(np.arctan2(W_[:,0,2],W_[:,2,2]))),f(g),f((m.sum(1)>0).astype(int)),t))
    np.savez_compressed(HERE/f'data/facts_{OUT}.npz',bends=np.log(w),**{k:np.array([r[i] for r in rows]) for i,k in enumerate(('block','site','photographs','yaw','group','sky','sun'))});print(len(rows),'cases')
