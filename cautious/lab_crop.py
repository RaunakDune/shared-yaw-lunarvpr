"""Pictures of the POLAR stereo dataset cut to the sand.   python lab_crop.py IN OUT      IN: pictures of lab_get.py
Three squares of 523 pixels, close to the size that the networks read, from every picture. Position A looks along the box, position C from its side, 1.5 m from the terrain. The squares leave out walls, floor and lamps and are the same for all twelve terrains. They were placed by looking at the box, before any score."""
import sys
from pathlib import Path
from PIL import Image
BOX={'A':[(.17,.30),(.365,.30),(.56,.30)],'C':[(.16,.30),(.33,.26),(.46,.34)]};S=523
if __name__=='__main__':
    I,O=map(Path,sys.argv[1:3]);O.mkdir(parents=True,exist_ok=True);n=0
    for p in sorted(I.glob('*.png')):
        x=Image.open(p).convert('L');w,h=x.size;t,pos,sun,cam=p.stem.split('_')
        for k,(a,b) in enumerate(BOX[pos[0]]):a,b=round(a*w),round(b*h);x.crop((a,b,a+S,b+S)).resize((512,512),Image.LANCZOS).save(O/f'{t}_{pos[0]}_{sun}_{cam}_{k}.jpg',quality=95);n+=1
    print(n,'pictures')
