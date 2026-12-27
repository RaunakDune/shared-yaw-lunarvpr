"""Chandrayaan-3: nineteen photographs of the navigation cameras of the rover Pragyan against the LROC terrain model of the site, with the frozen settings.
   python ch3.py images NAVCAM_DIR SUN.csv OUTDIR      photographs in the layout of the earlier studies (512 pixels, 46 degrees, black where nothing was photographed). The gray level of the sky, the median of the top 40 rows, is subtracted, since the cameras give a sky of 28 to 38 instead of zero
   python ch3.py prepare                               their skylines, from the original dense/ tools, no map
   python ch3.py score                                 scores of every photograph at 211 places
Every photograph has its own position within 60 m of the listed coordinate, its own heading and its own tilt. Scores of several photographs are added."""
import os,sys,csv
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;MODE=sys.argv[1];D=HERE/'data/ch3';F=21/.015;EYE=.9
if MODE=='images':
    import cv2
    I=[];K=[];R=[];S=list(csv.DictReader(open(sys.argv[3])));out=Path(sys.argv[4]);out.mkdir(parents=True,exist_ok=True);S.sort(key=lambda r:r['time']);U,V=np.meshgrid(np.arange(512)-255.5,255.5-np.arange(512));p=np.deg2rad(-11.)
    for r in S:
        a=cv2.imread(str(Path(sys.argv[2])/r['name']),0).astype('f');a=np.maximum(a-np.median(a[:40]),0);s=600/F;M=np.float32([[s,0,255.5-511.5*s],[0,s,255.5-511.5*s]]);a=cv2.GaussianBlur(a,(0,0),.5/s*.7);b=cv2.warpAffine(a,M,(512,512),flags=cv2.INTER_LINEAR);k=cv2.warpAffine(np.ones_like(a),M,(512,512),flags=cv2.INTER_LINEAR)>.999;m=np.median(b[k&(V/600<np.tan(np.deg2rad(6.)))]);I.append(np.where(k,np.clip(b/m*110,0,255),0).astype('uint8'));K.append(k);R.append(np.stack([[1,0,0],[0,np.cos(p),-np.sin(p)],[0,np.sin(p),np.cos(p)]],1))
    np.savez_compressed(out/'ch3.npz',image=np.array(I),cover=np.packbits(np.array(K),axis=2),R=np.array(R),sun=np.array([[float(r['azimuth']),float(r['elevation'])] for r in S]),name=np.array([r['name'] for r in S]),time=np.array([r['time'] for r in S]));print(len(I),'photographs, axis',np.round(R[0][:,2],3))
elif MODE=='prepare':
    sys.argv=sys.argv[:1];CO=Path(os.environ['CAMERA_OFFSET']).resolve();__file__=str(CO/'scene.py');exec(compile((CO/'scene.py').read_text().split('\ndef station(j):')[0],'scene','exec'))
    o=dict(np.load(D/'ch3.npz'));K=np.unpackbits(o['cover'],axis=2).astype(bool);E=[]
    for im,k in zip(o['image'],K):
        e=observe(im,True)[0]
        for c,u in enumerate(18+5*np.arange(96)):
            v=int(np.clip(round(e[c,0]),0,511));up=k[max(0,v-12):max(1,v-4),max(0,u-2):u+3]      # sky must have been photographed right above the edge
            if not up.all():e[c,1]=0
        E.append(e)
    E=np.array(E);np.savez_compressed(D/'obs.npz',edge=E,R=o['R'],sun=o['sun'],name=o['name'],time=o['time']);print('columns with a skyline',np.round((E[:,:,1]>=.1).mean(1),2))
elif MODE=='score':
    import time,importlib.util
    from match import *
    sp=importlib.util.spec_from_file_location('polrun',HERE/'run.py');pol=importlib.util.module_from_spec(sp);sp.loader.exec_module(pol);torch.set_grad_enabled(False);dev='cuda';P=pol.P;DRY=bool(os.environ.get('DRY'));t0=time.time();rng=np.random.default_rng(770011)
    G_=np.load(D/'ch3_ground.npz');z=(np.cumsum(np.cumsum(G_['z'],1),0)/50.).astype('f4');M=Map([(z,5.,0,0,7990.),(G_['far'],240.,0,0,33000.)],dev);k=np.unpackbits(G_['nac'])[:3200*3200].reshape(3200,3200).astype('f4');import cv2;inside=cv2.blur(k,(401,401))>.97       # one kilometer or more inside the NAC strip
    def places(n,apart,reach):
        out=[]
        while len(out)<n:
            p=rng.uniform(-reach,reach,2);i,j=int(1599.5-p[1]/5),int(1599.5+p[0]/5)
            if np.hypot(*p)>reach or np.hypot(*p)<apart or not (0<=i<3200 and 0<=j<3200) or not inside[i,j] or any(np.hypot(*(p-o))<apart for o in out):continue
            x=torch.tensor([[p[0]+30,p[0]-30,p[0],p[0]]],dtype=torch.float32,device=dev);y=torch.tensor([[p[1],p[1],p[1]+30,p[1]-30]],dtype=torch.float32,device=dev);h=M.height(x,y)[0]
            if torch.rad2deg(torch.atan(torch.hypot(h[0]-h[1],h[2]-h[3])/60))<=15:out.append(p)
        return np.array(out)
    C=np.r_[[[0.,0.]],places(10,600,5000),places(200,300,8000)];q=dict(pol.Q0,lim=1.5,kd=0.,pd=.1);s=pol.S;RA=RAD[RAD<24000];o=np.load(D/'obs.npz');n=len(o['edge']);new=np.load(D/'net_ch3.npz')['logp'] if not DRY else np.random.default_rng(1).normal(size=(n,72));old=np.load(D/'old_ch3.npz')['logp'] if not DRY else new;E=o['edge'] if not DRY else o['edge'][:,::-1].copy();sets=[np.arange(11)]+[np.r_[0,11+20*b+np.arange(20)] for b in range(10)];S={};H={};Pn={}
    for si,ix in enumerate(sets):
        h,d=skyline(M,(C[ix][:,None]+P[None]).reshape(-1,2),q,eye=EYE,rad=RA);B=[(h,1/(q['s0']**2+torch.rad2deg(q['s1']/d)**2),torch.full_like(h,.5))]
        for name,views in [(str(i),[i]) for i in range(n)]+[('all, one position',list(range(n)))]:
            v=np.array(views);g=np.arange(len(v));y,m,vis,ax=stitch(E[v],600.,o['R'][v],g,q);G=first(B,y,m,m,g,q)
            if not G:continue
            az=o['sun'][v,0];a0=az[0]
            for method in ('none','frozen','new'):
                if method=='none':L,info=second(G,B,len(ix),q)
                else:
                    ss=dict(pol.S0,most=0.,soft=0.,flat=.5) if method=='frozen' else s;b,lw=pol.bends(ss);L,info=second(G,B,len(ix),q,sunlight(torch.as_tensor((old if method=='frozen' else new)[v],dtype=torch.float32,device=dev),ax-(az-a0),g,a0,ss,b),lw)
                S[method,name,si]=L.cpu().numpy().astype(float)
                if si==0:H[method,name]=(float(info['heading'][0])+ax[0])%360;Pn[method,name]=P[info['position'][0]]
        print(si,round(time.time()-t0),'s',flush=True)
    if DRY:print({k:v.shape for k,v in list(S.items())[:3]});sys.exit()
    np.savez(D/'scores.npz',places=C,sets=np.array([np.pad(i,(0,21-len(i)),constant_values=-1) for i in sets]),names=o['name'],**{'|'.join(map(str,k)):v for k,v in S.items()},**{'H|'+'|'.join(k):v for k,v in H.items()},**{'P|'+'|'.join(k):v for k,v in Pn.items()});print('done')
