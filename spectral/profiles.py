"""Export measured profiles and a fixed example per mission after evaluation."""
import numpy as np
import study as s
from pathlib import Path

def plot():
    s.verify()
    panels=[];records=[];Z=[];M=[]
    for m in (15,16,17):
        ids,E,f,L,T=s.inputs(m,False)
        y=s.p.labels(m,ids)
        bank=s.Bank(T)
        links=[];diagnostic=[]
        for j,g in enumerate(ids):
            parts=s.reconstruct(g,L,E,f)
            links.append(len(parts)==1 and parts[0][0]==len(g))
            for k,(n,z,w) in enumerate(parts):
                records.append((m,j,k,n))
                Z.append(z)
                M.append(w)
                if k==0:
                    shift=bank.score(z,w)[1][y[j]]
                    ref=np.roll(bank.z[y[j]],-shift)
                    residual=z[w]-ref[w]
                    bias=np.median(residual)
                    diagnostic.append([bias,np.median(abs(residual-bias))])
                    if j==0:panels.append((m,j,n,z,w,ref))
        print('median bias and median absolute centered error',np.median(diagnostic,axis=0))
        print('mission, fully connected, groups',m,sum(links),len(ids))
    np.savez_compressed('profiles.npz',index=records,elevation=Z,valid=M)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="732" viewBox="0 0 940 732">',
         '<title>Reconstructed horizon profiles in the first sweep per mission</title>',
         '<rect width="100%" height="100%" fill="#fafaf8"/>',
         '<g fill="#172f3f" font-family="Arial,sans-serif">']
    def text(x,y,v,size=14,bold=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{v}</text>')
    text(24,34,'How much of the horizon did the camera sweep recover?',23,700)
    text(24,60,'First panorama per mission, largest connected component. Elevations in degrees relative to the fitted plane.')
    for k,(color,title) in enumerate([('#076d78','Measured horizon'),('#ae5425','True station DEM aligned by circular correlation')]):
        x=25+k*240
        svg.append(f'<path d="M{x} 83h28" stroke="{color}" stroke-width="3"/>')
        text(x+36,88,title)
    for i,(m,j,n,z,w,ref) in enumerate(panels):
        top=139+i*189
        text(25,top-10,f'Apollo {m}     /     {n} linked frames     /     {w.mean():.0%} angular coverage',16,700)
        lo=np.floor(min(z[w].min(),ref.min()))
        hi=np.ceil(max(z[w].max(),ref.max()))
        def x(q):return 66+836*q/720
        def y(a):return top+122*(hi-a)/max(hi-lo,.1)
        for u in (lo,(lo+hi)/2,hi):
            svg.append(f'<path d="M66 {y(u)}h836" stroke="#d4dbdb"/>')
            text(25,y(u)+4,f'{u:g}°',12)
        for a in range(0,361,90):text(x(2*a)-10,top+141,f'{a}°',12)
        for v,mask,color in [(ref,np.ones_like(w),'#ae5425'),(z,w,'#076d78')]:
            path=' '.join(('L' if q and mask[q-1] else 'M')+f'{x(q):.1f},{y(v[q]):.1f}' for q in np.flatnonzero(mask))
            svg.append(f'<path d="{path}" stroke="{color}" stroke-width="1.8" fill="none"/>')
    text(24,710,'Horizontal axis shows relative bearing. Gaps in the measured trace have no supported horizon samples.')
    Path('examples.svg').write_bytes(('\n'.join(svg+['</g></svg>'])+'\n').encode())

if __name__=='__main__':plot()
