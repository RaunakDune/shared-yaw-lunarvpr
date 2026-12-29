"""Pictures of the POLAR stereo dataset of NASA Ames (Wong and others 2017).   python lab_get.py DIR      writes DIR/out/{terrain}_{position}{distance in mm}_{lamp direction}_{camera}.png and DIR/log.json
Twelve terrains, lit by the low lamp alone, seen from the positions A and C at 1.5 m by both cameras. Of the exposures the one whose bright parts of the middle come closest to 0.7 of the range is taken. Position B looks at the front of the box and is left out."""
import subprocess,zipfile,re,sys,json,numpy as np,cv2
from pathlib import Path
D=Path(sys.argv[1]);(D/'out').mkdir(parents=True,exist_ok=True);N='Terrain01_LargeOnly Terrain02_1BigRock Terrain03_MeanDistr Terrain04_MeanDistr Terrain05_MeanDistr Terrain06_Smooth Terrain07_LargeSmallRocksSide Terrain08_1BigRock Terrain09_MediumOnly Terrain10_MediumOnly Terrain11_FreshCrater Terrain12_OldCrater'.split();log={}
for n in N:
    z=D/f'{n}.zip'
    if not z.exists():subprocess.run(['curl','-s','--retry','3','-o',str(z),f'https://ti.arc.nasa.gov/dataset/IRG_PolarDB/PolarDB_download/{n}.zip'],check=True)
    Z=zipfile.ZipFile(z);G={}
    for i in Z.namelist():
        m=re.search(r'Pos([ABC])_(\d+)_(L\w+)/(Sun_(\d+)|NoSun)/Cam([LR])_\d+_(\d+)\.png$',i)
        if m and m.group(3)=='Loff' and m.group(5) and m.group(1)!='B':G.setdefault((m.group(1),m.group(2),int(m.group(5)),m.group(6)),{})[int(m.group(7))]=i
    for (p,d,s,c),E in sorted(G.items()):
        best=None
        for ms in sorted(E):
            x=cv2.imdecode(np.frombuffer(Z.read(E[ms]),'uint8'),cv2.IMREAD_UNCHANGED).astype('f')/4095.;v=float(np.percentile(x[280:900,400:1500],95));q=abs(np.log(max(v,1e-4)/.7)) if v<.97 else 9.
            if best is None or q<best[0]:best=(q,ms,v,x)
        q,ms,v,x=best;k=f'{n[7:9]}_{p}{d}_{s:03d}_{c}';cv2.imwrite(str(D/f'out/{k}.png'),(255*np.clip(x,0,1)**(1/2.2)).astype('uint8'));log[k]=(ms,round(v,3),*x.shape)
    z.unlink();print(n,len(G),flush=True)
json.dump(log,open(D/'log.json','w'))
