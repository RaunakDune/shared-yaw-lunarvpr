"""After the scores were known: misfit of the Surveyor skylines on a grid of places around the lander, width 350 to 365 degrees.  python surveyor_near.py"""
import numpy as np,torch
from pathlib import Path
from rise import *
torch.set_grad_enabled(False);HERE=Path(__file__).resolve().parent;dev='cuda';D=HERE/'data';Y=np.load(D/'surveyor_sky.npz')
for w,reach,step in (('7',1500,50.),('7',150,10.),('3',500,20.),('3',100,5.)):
    G=np.load(D/f'surveyor_ground{w}.npz');M=Map([(G['z'],5.,0,0,7990.),(G['far'],120.,0,0,35900.)],dev);v=np.arange(-reach,reach+1,step);P=np.array([(a,b) for a in v for b in v]);h,d=skyline(M,P,{},eye=1.6,rad=RAD[RAD<33000]);y,m=Y[f'y{w}'],Y[f'm{w}']>0;x=np.arange(720)/2;B=torch.full((len(P),),9.,device=dev);S=torch.zeros(len(P),2,device=dev)
    for W_ in (350.,355.,360.,365.):
        a=x[m]*W_/360;r=torch.as_tensor(y[m]*W_/360,device=dev).float()
        for s in np.arange(0,360,1.):
            t=(a+s)%360;Q=torch.as_tensor(np.linalg.qr(np.c_[np.cos(np.deg2rad(t)),np.sin(np.deg2rad(t)),np.ones(len(t))])[0],device=dev).float();T=h[:,torch.as_tensor(np.rint(t*2).astype(int)%720,device=dev)]-r;e=torch.sqrt(((T-(T@Q)@Q.T)**2).mean(1));k=e<B;B=torch.where(k,e,B);S[k]=torch.tensor([W_,s],device=dev,dtype=torch.float32)
    o=B.argsort()[:6].tolist();c=int(np.hypot(*P.T).argmin());print('Surveyor',w,'within',reach,'m: misfit quartiles',np.round(np.percentile(B.cpu().numpy(),[0,1,25,50,75]),2),'at the listed coordinate %.2f'%B[c].item(),'best',[(P[i].tolist(),round(B[i].item(),3),S[i].tolist()) for i in o],flush=True)
