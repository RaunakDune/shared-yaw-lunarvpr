"""Scores and headings of the eight Chang'e 3 panoramas with the frozen settings.  python ce3score.py       DRY=1 uses mirrored skylines and random Sun outputs and prints only run time
none     true skyline, no Sun      frozen   Sun as frozen in ../sun_heading      new   Sun network and unknown bend of this study
Writes ce3.csv (decisions), ce3_wide.csv (rank among 201 places, scored in ten groups of twenty wrong places that each include the true one) and ce3_headings.csv (every wide photograph)."""
import csv,time
from match import *
import importlib.util
sp=importlib.util.spec_from_file_location('polrun',HERE/'run.py');pol=importlib.util.module_from_spec(sp);sp.loader.exec_module(pol);from joint import sparse
torch.set_grad_enabled(False);dev='cuda';D=HERE/'data/ce3';DRY=bool(os.environ.get('DRY'));P=pol.P;EYE={'rover':1.5,'lander':2.6}
def places(rng,n,apart,reach,M):
    """Random wrong places inside the NAC model, on ground no steeper than 15 degrees, away from the lander and from each other."""
    out=[]
    while len(out)<n:
        p=rng.uniform(-reach,reach,2)
        if p[0]<-5400 or np.hypot(*p)>reach or np.hypot(*p)<apart or any(np.hypot(*(p-o))<apart for o in out):continue
        x=torch.tensor([[p[0]+30,p[0]-30,p[0],p[0]]],dtype=torch.float32,device=dev);y=torch.tensor([[p[1],p[1],p[1]+30,p[1]-30]],dtype=torch.float32,device=dev);z=M.height(x,y)[0]
        if torch.rad2deg(torch.atan(torch.hypot(z[0]-z[1],z[2]-z[3])/60))<=15:out.append(p)
    return np.array(out)
def peak(lp):
    lp=torch.as_tensor(lp,device=dev).float();import sunnet;return sunnet.errors(lp,torch.zeros(len(lp),device=dev)).cpu().numpy()%360
def straight(rel,B):
    w=lambda a:(a+180)%360-180;t=w(np.asarray(rel,float)).copy()
    for _ in range(80):t=w(rel)+B*np.sin(np.deg2rad(t))
    return w(t)
if __name__=='__main__':
    G_=np.load(D/'ground.npz');M=Map([(G_['z'],5.,0,0,7990.),(G_['far'],240.,0,0,33000.)],dev);RA=RAD[RAD<24000];q=dict(pol.Q0,lim=1.5,kd=0.,pd=.1);s=pol.S;t0=time.time()
    ten=places(np.random.default_rng(770001),10,600,5000,M);many=places(np.random.default_rng(770002),200,300,8000,M);bank={}
    for e in EYE:
        for k,C in [('ten',np.r_[[[0,0]],ten])]+[(b,np.r_[[[0,0]],many[20*b:20*b+20]]) for b in range(10)]:h,d=skyline(M,(C[:,None]+P[None]).reshape(-1,2),q,eye=EYE[e],rad=RA);bank[e,k]=(h,1/(q['s0']**2+torch.rad2deg(q['s1']/d)**2),torch.full_like(h,.5))
    print('skylines',round(time.time()-t0),'s',flush=True);rows=[];wide=[];heads=[]
    for i in range(8):
        o=np.load(D/f'obs_{i}.npz');n=len(o['edge']);az=float(o['sun'][0]);name=str(o['name']);e=name.split(' ')[0].strip(',');new=np.load(D/f'net_ce3_{i}.npz')['logp'] if not DRY else np.random.default_rng(i).normal(size=(n,72));old=np.load(D/f'old_ce3_{i}.npz')['logp'] if not DRY else new;edge=o['edge'] if not DRY else o['edge'][:,::-1].copy()
        for links in ('full','sparse'):
            g=np.zeros(n,int) if links=='full' else np.asarray(sparse(np.zeros(n,int),900+i,0));y,m,vis,ax=stitch(edge,600.,o['R'],g,q)
            for which in ('all','six'):
                v=pol.pick(n,which)
                more={}
                for set_ in ('ten',*range(10)):
                    B=[bank[e,set_]];N=len(B[0][0])//len(P);G=first(B,y[v],m[v],m[v],g[v],q)
                    for method in ('none','frozen','new'):
                        if method=='none':L,info=second(G,B,N,q)
                        else:z=old if method=='frozen' else new;ss=dict(pol.S0,most=0.,soft=0.,flat=.5) if method=='frozen' else s;b,lw=pol.bends(ss);L,info=second(G,B,N,q,sunlight(torch.as_tensor(z[v],dtype=torch.float32,device=dev),ax[v],g[v],az,ss,b),lw)
                        L=L.cpu().numpy().astype(float);p=P[info['position'][0]];base_=dict(panorama=i,name=name,links=links,views=which,method=method,groups=len(np.unique(g[v])),used=int((m[v].sum(1)>0).sum()),rank=int((L>=L[0]).sum()),east=p[0],north=p[1],position_error=round(float(np.hypot(*(p-o['place']))),1))
                        if set_=='ten':h_=float(info['heading'][0]);j=v[g[v]==np.unique(g[v],return_counts=True)[0][np.unique(g[v],return_counts=True)[1].argmax()]];c=np.deg2rad(o['yaw'][j]-ax[j]);t=np.rad2deg(np.arctan2(np.sin(c).mean(),np.cos(c).mean()));rows.append(dict(**base_,heading_error=round(float((h_-t+180)%360-180),1),**{f'score{k}':round(x,4) for k,x in enumerate(L)}))
                        else:more[method]=more.get(method,0)+int((L[1:]>=L[0]).sum())
                wide+=[dict(panorama=i,name=name,links=links,views=which,method=k,rank=1+c,places=201) for k,c in more.items()]
        A=(az-o['yaw']+180)%360-180;y,m,vis,ax=stitch(edge,600.,o['R'],np.zeros(n,int),q);b,lw=pol.bends(s);ev=torch.logsumexp(sunlight(torch.as_tensor(new,dtype=torch.float32,device=dev),ax,np.zeros(n,int),az,s,b)[0],1)+lw;Bh=float(b[int(ev.argmax())]);po,pn=peak(old),peak(new);w=lambda a:(a+180)%360-180
        for k in range(n):heads.append(dict(panorama=i,name=name,photograph=k,true=round(float(A[k]),1),old_error=round(float(w(po[k]-A[k])),1),new_error=round(float(w(pn[k]-A[k])),1),bend=Bh,corrected_error=round(float(w(straight(pn[k:k+1],Bh)[0]-A[k])),1)))
        print(i,round(time.time()-t0),'s',flush=True)
    if DRY:sys.exit()
    for f,r in (('ce3.csv',rows),('ce3_wide.csv',wide),('ce3_headings.csv',heads)):
        with open(HERE/f,'w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
    np.savez(D/'places.npz',ten=ten,many=many)
