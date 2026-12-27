"""Public inputs of this study into src/.  python fetch.py pcam | tcam | sfs | lola | strip"""
import sys,os,re,io,zipfile,urllib.request,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
SRC=Path(__file__).resolve().parent/'src';CE='http://planetary.s3.amazonaws.com/data/change3/';ZEN='https://zenodo.org/api/records/17954508/files/A3CLR22_%s.zip/content';PGDA='https://pgda.gsfc.nasa.gov/data/LOLA_20mpp/'
SFS=['0_Amundsen_Rim','1_Nobile_Rim_2','2_Haworth','3_Faustini_Rim_A','4_deGerlache_Rim_2','5_Connecting_Ridge_Extension','6_Connecting_Ridge','7_Nobile_Rim_1','8_Peak_Near_Shackleton','10_Leibnitz_Beta_Plateau','11_Malapert_Massif','12_deGerlache_Kocher_Massif']
def read(url,a=None,b=None):return urllib.request.urlopen(urllib.request.Request(url,headers={'Range':f'bytes={a}-{b}'} if b else {}),timeout=300).read()
def get(url,path):
    path=Path(path)
    if path.exists():return
    path.parent.mkdir(parents=True,exist_ok=True)
    for t in range(5):
        try:
            tmp=path.with_suffix(path.suffix+'.part')
            with urllib.request.urlopen(url,timeout=120) as r,open(tmp,'wb') as f:
                while (b:=r.read(1<<20)):f.write(b)
            tmp.rename(path);return
        except Exception as e:print('retry',url,e,flush=True);time.sleep(3*(t+1))
    raise SystemExit('failed '+url)
class Remote(io.RawIOBase):
    """A file on a server read by byte ranges, so that single members of a zip archive can be taken."""
    def __init__(s,url):s.url=url;s.pos=0;r=urllib.request.urlopen(urllib.request.Request(url,headers={'Range':'bytes=0-0'}),timeout=120);s.size=int(r.headers['Content-Range'].split('/')[1])
    def seekable(s):return True
    def readable(s):return True
    def tell(s):return s.pos
    def seek(s,o,w=0):s.pos=o if w==0 else s.pos+o if w==1 else s.size+o;return s.pos
    def readinto(s,b):
        n=min(len(b),s.size-s.pos)
        if n<=0:return 0
        d=read(s.url,s.pos,s.pos+n-1);b[:len(d)]=d;s.pos+=len(d);return len(d)
def links(page,pat):return sorted(set(re.findall(pat,read(CE+page).decode('latin1'))))
def many(L):
    with ThreadPoolExecutor(6) as ex:list(ex.map(lambda u:get(CE+u,SRC/'ce3'/u),L));print(len(L),'files')
if __name__=='__main__':
    w=sys.argv[1]
    if w=='pcam':many(links('pcam.html',r'pcam/img/PCAML-[CQ]-\d+_SCI_N_\d+_\d+_A_2B\.IMG'))
    if w=='tcam':
        import numpy as np
        def meta(u):h=read(CE+u,0,9000).decode('latin1');c=[float(x) for x in re.search(r'CENTER_POINT_OBSERVE_VECTOR\s*=\s*\((.*?)\)',h)[1].split(',')];return u,re.search(r'_(\d{4})_A',u)[1],round(float(np.rad2deg(np.arctan2(c[1],c[0]))%360)/4),round(float(np.rad2deg(np.arcsin(c[2]/np.linalg.norm(c))))/6),float(re.search(r'EXPOSURE_DURATION\s*=\s*([\d.]+)',h)[1])
        L=sorted(links('tcam.html',r'tcam/img/TCAM[^"<> ]*_(?:0004|0010|0011)_A_2B\.IMG'),key=lambda u:re.search(r'_(\d{14})_',u)[1]);P={}
        with ThreadPoolExecutor(16) as ex:
            for u,s,a,e,t in ex.map(meta,L):P.setdefault((s,a,e),[]).append((t,u))
        many([sorted(v,key=lambda x:x[0])[len(v)//2][1] for v in P.values()])       # every pointing was taken three or six times
    if w=='sfs':
        for n in SFS:
            for i in (z:=zipfile.ZipFile(io.BufferedReader(Remote(ZEN%n),1<<22))).infolist():
                if re.search(r'/A3\d*_GLD(ELEV|DIFF|MASK)_005.tif$',i.filename):
                    o=SRC/'sfs'/f'A3CLR22_{n}__{Path(i.filename).name}'
                    if not o.exists():o.parent.mkdir(parents=True,exist_ok=True);o.write_bytes(z.read(i));print(o.name,flush=True)
    if w=='lola':
        for f in ('LDEM_60S_240MPP_ADJ.TIF','LDEM_80S_20MPP_ADJ.TIF'):get(PGDA+f,SRC/'lola'/f)
    if w=='strip':a=((90-44)*128-160)*92160;(SRC/'band44.img').write_bytes(read('https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/ldem_128.img',a,a+320*92160-1))
