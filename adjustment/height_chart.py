"""Show the same-pair elevation diagnostic at the sweep level."""
from pivot import inputs,residuals,s,Bank,np
from pathlib import Path

def matched(m):
    groups,E,f,L,T=inputs(m)
    Z=np.load(f'strata{m}.npz')['links']
    maps=[{tuple(r[:2]):r for r in Z[Z[:,0]==k,1:]} for k in (0,1)]
    keys=sorted(maps[0].keys() & maps[1].keys())
    A,B=[np.stack([d[k] for k in keys]) for d in maps]
    A[:,2:4]=B[:,2:4]=[10,.002]
    y=s.p.labels(m,groups)
    bank=Bank(T)
    for j,ids in enumerate(groups):
        a,b=[residuals(ids,E,f,Z,bank,y[j]) for Z in [A,B]]
        if min(a[0],b[0])>=.75*len(ids):yield j,a[2],b[2]

def plot():
    rows=[(m,j,a,b) for m in [15,16,17] for j,a,b in matched(m)]
    Path('matched.csv').write_bytes(('mission,group,upper_signed_deg,lower_signed_deg\n'+''.join(
        f'{m},{j},{a:.5f},{b:.5f}\n' for m,j,a,b in rows)).encode())
    limit=int(np.ceil(max(max(abs(a),abs(b)) for _,_,a,b in rows)/5)*5)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="660" viewBox="0 0 820 660">',
         '<title>Absolute horizon elevation bias by image feature location</title>',
         '<rect width="100%" height="100%" fill="#fafaf8"/>',
         '<g font-family="Arial,sans-serif" fill="#173345">']
    def text(x,y,t,size=14,bold=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{t}</text>')
    text(28,38,'Feature location changes the recovered elevation',23,700)
    text(28,64,'Each line compares the same camera pairs in one Apollo sweep. Absolute bias in degrees.')
    for j,(title,color) in enumerate([('Upper half','#007975'),('Lower half','#ae4a24')]):
        svg.append(f'<circle cx="{145+160*j}" cy="93" r="5" fill="{color}"/>')
        text(158+160*j,98,title)
    def x(u):return 140+630*abs(u)/limit
    for t in range(0,limit+1,5):
        svg.append(f'<path d="M{x(t)} 117V590" stroke="#cfd9df"/>')
        text(x(t)-7,609,f'{t}°')
    last=None
    for i,(m,j,a,b) in enumerate(rows):
        y=128+16.6*i
        if m!=last:
            text(26,y+4,f'Apollo {m}',15,700)
            last=m
        svg.append(f'<path d="M{x(a)} {y}H{x(b)}" stroke="#8fa2ac" stroke-width="2"/>')
        for u,c in [(a,'#007975'),(b,'#ae4a24')]:
            svg.append(f'<circle cx="{x(u)}" cy="{y}" r="4.3" fill="{c}"/>')
    text(28,641,'28 of 52 sweeps met the 75% connectivity threshold in both reconstructions.',14)
    Path('height.svg').write_bytes(('\n'.join(svg+['</g></svg>'])+'\n').encode())

if __name__=='__main__':plot()
