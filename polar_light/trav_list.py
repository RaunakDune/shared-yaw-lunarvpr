"""Lists the files of the POLAR Traverse zips without downloading them."""
import io,zipfile,urllib.request,json,sys
class Remote(io.RawIOBase):
    def __init__(s,u):s.u=u;s.p=0;r=urllib.request.urlopen(urllib.request.Request(u,method='HEAD'),timeout=60);s.n=int(r.headers['Content-Length']);s.c={}
    def seekable(s):return True
    def readable(s):return True
    def tell(s):return s.p
    def seek(s,o,w=0):s.p=o if w==0 else s.p+o if w==1 else s.n+o;return s.p
    def readinto(s,buf):
        k=min(len(buf),s.n-s.p)
        if k<=0:return 0
        r=urllib.request.urlopen(urllib.request.Request(s.u,headers={'Range':f'bytes={s.p}-{s.p+k-1}'}),timeout=120);b=r.read();buf[:len(b)]=b;s.p+=len(b);return len(b)
if __name__=='__main__':
    out={}
    for v in (1,2,3,4):
        z=zipfile.ZipFile(io.BufferedReader(Remote(f'https://ti.arc.nasa.gov/dataset/PolarTrav/downloads/View{v}.zip'),1<<20));out[v]=[(i.filename,i.header_offset,i.compress_size,i.file_size,i.compress_type) for i in z.infolist()];print(v,len(out[v]),out[v][:6],flush=True)
    json.dump(out,open('trav/list.json','w'))
