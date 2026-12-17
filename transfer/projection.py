"""Exploratory zero-roll solver for DESPINA's additive elevation model."""
import numpy as np

def solve(terrain,edges):
    f=256/np.tan(np.deg2rad(24.5))
    x=np.arange(18,494,5)-255.5
    angles=np.arange(720)[:,None]*5+10*np.rad2deg(np.arctan(x/f))
    i=np.floor(angles).astype(int)
    frac=angles-i
    H=terrain[:,i%3600]*(1-frac)+terrain[:,(i+1)%3600]*frac
    H=H.reshape(-1,96)
    y,w=edges.reshape(-1,96,2).transpose(2,0,1)
    el=np.rad2deg(np.arctan((255.5-y)/np.hypot(f,x)))
    w=w/np.maximum(w.sum(1,keepdims=True),1e-9)
    pitch=H@w.T-(el*w).sum(1)
    mse=(H*H)@w.T-2*H@(el*w).T+(el*el*w).sum(1)-pitch*pitch
    score=-mse.T.reshape(*edges.shape[:-2],len(terrain),720)
    return score.max(-1),score.argmax(-1)*.5

if __name__=='__main__':
    a=np.load('synthetic.npz')
    truth=a['truth']
    for name in ['same','offset','smooth','lola']:
        scores,yaw=solve(a['map_'+name],a['edges'])
        pred=scores.argmax(2)
        valid=(a['edges'][...,1].mean(-1)>=.1)&((scores==scores.max(2,keepdims=True)).sum(2)==1)
        ok=(pred==truth)&valid
        err=abs((np.take_along_axis(yaw,pred[...,None],2)[...,0]-a['heading']+180)%360-180)
        print(name,'DESPINA, shaded, supplied contour')
        print('correct',ok.sum(1),'both',ok.reshape(3,2,12).all(1).sum(1),'correct within 5 degrees',(ok&(err<=5)).sum(1))


    b=np.load('regions.npz')
    total=np.zeros(2,int)
    for lon in ['50','57','73','84']:
        edges=b[lon+'edges']
        scores,yaw=solve(b[lon+'terrain'],edges)
        hits=[]
        for arr in (b[lon+'joint'],scores):
            valid=(edges[...,1].mean(1)>=.1)&((arr==arr.max(1,keepdims=True)).sum(1)==1)
            hits.append((valid&(arr.argmax(1)==truth)).sum())
        print(lon,'joint and zero-roll',hits[0],hits[1])
        total+=hits
    print('Shaded holdout',total,'of 96')

    c=np.load('filtered.npz')
    for key,original,filtered in [
            ('Apollo',a['same'][0],c['joint']),
            ('zero roll',solve(a['map_same'],a['edges'][0])[0],solve(a['map_same'],c['edges'])[0])]:
        def winner(scores,edges):
            usable=(edges[...,1].mean(1)>=.1)&((scores==scores.max(1,keepdims=True)).sum(1)==1)
            return np.where(usable,scores.argmax(1),-1)
        before=winner(original,a['edges'][0])
        after=winner(filtered,c['edges'])
        print(key,'filtered',sum(after==truth),'of 24, changed',sum(before!=after))
