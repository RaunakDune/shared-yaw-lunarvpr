"""Compact decomposition of all attempts, including abstentions."""
from audit import *
summary=read('summary')
out=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="536" viewBox="0 0 960 536">',
     '<title>Station fixes per attempt under four stopping rules</title>',
     '<rect width="960" height="536" fill="#f6f8fb"/>',
     '<g font-family="Arial,sans-serif" fill="#192e44">']
def label(x,y,t,size=16,bold=400):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{t}</text>')
def box(x,y,w,h,c):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
colors=['#087469','#bc4923','#dbe3ed']
label(28,36,'What happens when the system can decline a fix?',25,700)
for x,c,t in zip([30,173,317],colors,['Correct','Wrong','Abstained']):
    box(x,59,17,14,c)
    label(x+24,72,t)
label(678,72,'Counts in the same order',15)
for i,(area,n,title) in enumerate([('Apollo',52,'Masked Apollo 15, 16 and 17'),('south',144,'South polar simulation below 1 degree')]):
    base=108+209*i
    label(30,base,title+f'   /   {n} attempts',19,700)
    for j,(key,t) in enumerate([('stop','First fix at 0.75'),('90','First fix at 0.90'),('99','First fix at 0.99'),('wait','Frame six at 0.75*')]):
        y=base+16+j*38
        if key=='wait':
            rows=[r for r in read('wait_six') if r['block'] in (test[3:6] if i==0 else test[6:])]
            a=sum(int(r['end_hit']) for r in rows)
            b=sum(int(r['end']) for r in rows)-a
        else:
            r=next(r for r in summary if r['area']==area and r['method']=='mix_active' and r['rule']==key and r['elevation']=='0')
            a,b=int(r['right']),int(r['errors'])
        label(30,y+17,t)
        x=200
        for cnt,col in zip([a,b,n-a-b],colors):
            w=540*cnt/n
            box(x,y,w,23,col)
            x+=w
        for xx,cnt in zip([775,830,890],[a,b,n-a-b]):label(xx,y+17,cnt,16,600)
label(30,516,'* Exploratory replay. Each bar includes all attempts. The polar sample repeats 48 stations at three Sun angles.',15)
out.append('</g></svg>')
Path('fixes.svg').write_bytes(('\n'.join(out)+'\n').encode())
