"""Run from dense/ before fitting. Use the same grids as range_learning."""
import sys
sys.path.insert(0,'../range_learning')
import surface as s
import numpy as np
offset=np.array([[0,0],[20,0],[-20,0],[0,20],[0,-20]])
def station(j):
    if s.m>=15:
        Z,h,far,coverage=s.tb.apollo(j)
        origin=np.zeros(2)
    else:
        Z,h,far,coverage=s.grid,s.step,None,1.
        origin=s.xy[j]
    p=np.array([[y,-10,0] for y in range(0,360,15) for _ in range(2)])
    lights=np.stack([s.tr.sun(a,17) for a in [90,270]]*24)
    ims=[];depth=[];eyes=[]
    for dx,dy in offset:
        I,D,e=s.render(Z,h,origin+[dx,dy],far,p,lights)
        ims.append(I);depth.append(D[::2,7::14,7::14]);eyes.append(e)
    return dict(im=np.stack(ims),depth=np.stack(depth),eye=np.array(eyes),coverage=coverage,
                q=np.empty((0,224,224),dtype=np.uint8))
if __name__=='__main__':
    s.out=s.Path('../coverage')
    s.station=station
    ms=list(map(int,sys.argv[1:]))
    for s.m in ms:s.make(s.m)
    s.encode(ms)
