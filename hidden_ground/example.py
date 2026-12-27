"""One development photograph from a low camera for the figure, with the skyline of the map and the profile of the ground.  python example.py BLOCK STATION OUT.npz"""
import sys,json;AR=sys.argv[1:];sys.argv=['x','x','turn'];from run import *
import cv2;b,j=AR[0],int(AR[1]);D=HERE/'data/turn';o=dict(np.load(D/f'obs{b}_{j}.npz'));Jn=json.loads((ground.TERR/f'block{b}.json').read_text());S=np.array(Jn['stations'])[j];T=ground.levels(b,'truth');MM=ground.levels(b,'map')
# the renderer draws the middle ground first, from the generator of the station
rng=np.random.default_rng(820000+100*int(b)+j);mid=ground.middle([(np.array(l[0]),*l[1:]) for l in T],S,rng,Jn['par']);e=float(o['high']);TM=Map([(mid,.5,0,0,255.)]+[(np.array(l[0]),l[1],l[2]-S[0],l[3]-S[1],l[4]-abs(S).max()) for l in T],dev);M=Map([(np.array(l[0]),*l[1:]) for l in MM],dev);rt=np.r_[np.arange(1,8,.1),np.arange(8,32,.25),np.arange(32,256,.5),np.arange(256,1500,2.),np.arange(1500,8000,8.),np.arange(8000,33000,64.)]
ht,rr=skyline(TM,np.zeros((1,2)),{},eye=e,rad=rt,chunk=1);hm,rm=skyline(M,S[None],{},eye=e,rad=RAD[RAD<33000]);u={**W,**KZ};m,g=near(M,S[None],rm,(1.,2.,4.),(0.,),u,e);ht,rr,hm,rm=(x[0].cpu().numpy() for x in (ht,rr,hm,rm));best=None
for i in range(len(o['C'])):
    C=o['C'][i];a=np.deg2rad(np.arange(720)/2);px=[]
    for h in (ht,hm):
        d=np.c_[np.sin(a)*np.cos(np.deg2rad(h)),np.sin(np.deg2rad(h)),np.cos(a)*np.cos(np.deg2rad(h))]@C;f=600*float(o['fs']);px.append(np.where(d[:,2:]>.2,np.c_[d[:,0]/d[:,2]*f+255.5+o['pp'][0],-d[:,1]/d[:,2]*f+255.5-o['pp'][1]],np.nan))
    k=np.flatnonzero((px[0][:,0]>5)&(px[0][:,0]<506));gap=np.median((ht-hm)[k]);c=(o['edge'][i][:,1]>=.1).mean();q=gap*c
    if best is None or q>best[0]:best=(q,i,k,px,gap)
q,i,k,px,gap=best;c=k[np.argsort((ht-hm)[k])[-len(k)//4]];x=np.arange(0,120.1,.5);A=np.deg2rad(c/2);t=torch.as_tensor
P_=lambda M_,s:M_.height(t((s[0]+np.sin(A)*x)[None],dtype=torch.float32,device=dev),t((s[1]+np.cos(A)*x)[None],dtype=torch.float32,device=dev))[0].cpu().numpy()
np.savez(AR[2],image=cv2.imread(str(D/f'frames/{b}_{j}_{i}.jpg'),0),edge=o['edge'][i],columns=k,truth=px[0][k],map=px[1][k],x=x,ground=P_(TM,(0,0)),mapped=P_(M,S),eye=e,azimuth=c/2,height_truth=ht[c],range_truth=rr[c],height_map=hm[c],range_map=rm[c],sun=o['sun']);print('photograph',i,'median gap %.2f deg'%gap,'azimuth',c/2,'horizon at %.0f m, %.2f deg; map %.0f m, %.2f deg'%(rr[c],ht[c],rm[c],hm[c]),'eye',e,'sun',o['sun'],'expected near edge (location, scale) for k 1, 2, 4',np.round(m[:,0,0,c].cpu().numpy(),2),np.round(g[:,0,0,c].cpu().numpy(),2),flush=True)
