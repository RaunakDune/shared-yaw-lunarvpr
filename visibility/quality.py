"""Per-frame observable quality, independent of labels and candidate map."""
import sys,hashlib,numpy as np,cv2
from pathlib import Path
def run(name):
    m=int(name[1:])
    root=Path('.') if name.startswith('p') else Path('../orientation' if 8<=m<=11 else '../morph_ot')
    f=root/f'query{m}.npz'
    q=np.load(f)
    rows=[]
    for image,ok in zip(q['im'],q['ok']):
        x=cv2.GaussianBlur(image.astype('f'),(3,3),.8)
        mask=cv2.erode(ok.astype('uint8'),np.ones((5,5),'uint8')).astype(bool)
        a,b=np.gradient(x)
        mag=np.hypot(a,b)
        rows.append([mask.mean(),(mask&(x>14)&(x<245)).mean(),(mask&(mag>4)).mean(),
                    (mask&(mag>10)).mean()])
    np.savez_compressed('quality_'+name+'.npz',Q=rows,pixels=q['pixels'],valid=q['valid'],
        sha=hashlib.sha256(f.read_bytes()).hexdigest())
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
