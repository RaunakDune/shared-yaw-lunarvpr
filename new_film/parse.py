"""List of all photographs in the image libraries of the Apollo Lunar Surface Journal, with the page and mission time at which each is discussed.   ALSJ=folder with alsj11.html to alsj17.html STUDIES=... python parse.py      writes catalog.json, which holds captions and is not published here"""
import os,re,json,html
from collections import OrderedDict,Counter
H=os.environ["ALSJ"]+"/";HS=os.environ["STUDIES"]+"/"
used=set()
for p in json.load(open(HS+"apollo16/pans_final.json")): used|=set(p["frames"])
for p in json.load(open(HS+"measured_focal/panoramas.json")): used|=set(p["frames"])
for p in json.load(open(HS+"sun_heading/pans.json"))["panoramas"]: used|={"%s-%d"%(p["magazine"],i) for i in range(p["first"],p["last"]+1)}
rows=[]
for m in (11,12,14,15,16,17):
    t=open(H+f"alsj{m}.html",errors="ignore").read()
    X=[(x.start(),x.group(1)) for x in re.finditer(r"(AS%d-\d{2,3}-\d{4,5})\s*(?:\([^)]{0,40}\)\s*)?\(\s*<a"%m,t)]
    seen={}
    for (a,f),(b,_) in zip(X,X[1:]+[(len(t),"")]):
        if f in seen:continue
        q=t[a:b];bl=re.search(r"<blockquote>(.*?)</blockquote>",q,re.S|re.I);c=bl.group(1) if bl else ""
        l=re.search(r"href=\"(a%d\.[\w.\-]+?)\.html#(\d+)\"[^>]*>\s*(\d{3}:\d{2}:\d{2})"%m,c)
        cap=re.sub(r"\s+"," ",html.unescape(re.sub(r"<[^>]+>"," ",c))).strip()
        seen[f]=1;rows.append(dict(mission=m,frame=f,page=l.group(1) if l else None,get=l.group(3) if l else None,caption=cap[:400],used=f in used))
json.dump(rows,open("catalog.json","w"))
for m in (11,12,14,15,16,17):
    r=[x for x in rows if x["mission"]==m];print(m,len(r),"used",sum(x["used"] for x in r))
    C=OrderedDict();last={}
    for x in r:
        mag=x["frame"].rsplit("-",1)[0];
        if x["page"]:last[mag]=x["page"]
        p=last.get(mag,"?");C.setdefault((mag,p),[0,0]);C[mag,p][x["used"]]+=1
    print("  ".join("%s %s %d/%d"%(k[0][5:],k[1].split(".",1)[-1],v[0],v[1]) for k,v in C.items()))
