"""Plot the validated angular profile from a simulated sightline."""
from pathlib import Path
import numpy as np
a=np.load('example.npz')
d=a['d']/1000
p=a['before']
q=a['after']
i,j=p.argmax(),q.argmax()
X=lambda t:85+27.5*t
Y=lambda t:225-250*t
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="516" viewBox="0 0 1020 516" role="img" aria-label="A perturbed lunar ridge at 560 metres drops below a ridge at 10.48 kilometres.">',
     '<rect width="1020" height="516" fill="#fafaf8"/>',
     '<g font-family="Segoe UI,Arial,sans-serif" fill="#203348">']
def label(x,y,value,size=15,fill='#203348',anchor='start',bold=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" fill="{fill}">{value}</text>')
def line(x,y,u,v,color='#d9dfdf',dash=''):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-dasharray="{dash or "none"}"/>')
blue='#1c6591'
red='#bf4d29'
label(44,43,'Which ridge forms the horizon?',28,bold=650)
label(44,73,'Simulated sightline   /   8.190° N, 95.856° E   /   Bearing 1.1°',16)
label(85,112,'Elevation angle (°)',14)
for y in [.2,0,-.2,-.4,-.6,-.8]:
    line(85,Y(y),965,Y(y))
    label(72,Y(y)+5,f'{y:.1f}',14,anchor='end')
for t in range(0,33,4):
    label(X(t),451,str(t),14,anchor='middle')
label(525,484,'Range from observer (km)',16,anchor='middle')
for arr,c,dash in [(p,blue,'5 3'),(q,red,'none')]:
    points=' '.join(f'{X(t):.2f},{Y(u):.2f}' for t,u in zip(d,arr))
    svg.append(f'<polyline points="{points}" stroke="{c}" stroke-width="2.4" stroke-dasharray="{dash}" fill="none"/>')
for k,arr,c,msg in [(i,p,blue,'Nominal   0.56 km'),(j,q,red,'Rerendered   10.48 km')]:
    x,y=X(d[k]),Y(arr[k])
    line(x,144,x,y,c)
    label(x-4,136,msg,16,c,bold=600)
    svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{c}" stroke="#fff"/>')
line(X(d[i]),Y(q[i]),156,302,red,'4 3')
label(161,312,'Old point after perturbation',14,red)
svg.append(f'<circle cx="{X(d[i])}" cy="{Y(q[i])}" r="4" stroke="{red}" stroke-width="2" fill="white"/>')
svg.append('</g></svg>')
Path('switch.svg').write_bytes(('\n'.join(svg)+'\n').encode())
