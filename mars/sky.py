"""Skyline program and sky rule of the lunar matcher on Curiosity photographs. Run from dense/ like ../new_film/doc.py.   python sky.py PICTURES      writes sky.jpg, sky.csv
Every 48th photograph of frames.json. Yellow: columns that the sky rule accepts, red: columns that the program marked and the rule refuses. NEGATIVE=1 gives both the negative of the photograph, in which the bright sky is dark."""
import os,sys,json,csv
from pathlib import Path
MH=Path(__file__).resolve().parent;PIC=Path(sys.argv[1]).resolve();G2=Path(os.environ.get('GALATEA2',MH.parent/'galatea2')).resolve();MF=Path(os.environ['MEASURED_FOCAL']).resolve();sys.argv=sys.argv[:1];__file__=str(MF/'newfilm.py')
exec(compile((MF/'newfilm.py').read_text().split("\nif __name__=='__main__':")[0],'newfilm','exec'));sys.path.insert(0,str(G2));import sky
F=json.loads((MH/'frames.json').read_text());L=[x[0] for v in F.values() for x in v][::48];I=np.stack([cv2.imread(str(PIC/f'{f}.jpg'),0) for f in L]);NEG=os.environ.get('NEGATIVE')=='1';I_=255-I if NEG else I;E=np.stack([cc.tr.extract(i) for i in I_]);C,p=sky.clean(I_,E,sky.rule());R=[];W=[]
for f,i,e,c in zip(L,I,E,C):
    m=cv2.cvtColor(i,cv2.COLOR_GRAY2BGR)
    for u,(y,w),(_,z) in zip(18+5*np.arange(96),e,c):
        if w>.1:cv2.circle(m,(int(u),int(y)),4,(0,255,255) if z>.1 else (0,0,255),-1)
    cv2.putText(m,str(len(R)),(8,500),0,1.6,(0,255,0),3);W.append(cv2.resize(m,(224,224),interpolation=cv2.INTER_AREA));R.append(dict(number=len(R),frame=f,marked=int((e[:,1]>.1).sum()),accepted=int((c[:,1]>.1).sum())))
W+=[np.zeros_like(W[0])]*(-len(W)%9);cv2.imwrite(str(MH/f"sky{'_negative' if NEG else ''}.jpg"),np.vstack([np.hstack(W[k:k+9]) for k in range(0,len(W),9)]),[1,85])
with open(MH/f"sky{'_negative' if NEG else ''}.csv",'w',newline='') as f:o=csv.DictWriter(f,R[0]);o.writeheader();o.writerows(R)
print(len(R),'photographs, with marked columns',sum(r['marked']>=24 for r in R),'accepted by the sky rule',sum(r['accepted']>=24 for r in R))
