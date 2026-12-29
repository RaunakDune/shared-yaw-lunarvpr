"""Pictures of the LunaPolaris dataset (van der Meer and others 2025, University of Luxembourg, CC BY 4.0), read out of the ROS bags on Zenodo without downloading them.   python luna_get.py SEQUENCE...
Every STEP seconds the next picture of the left camera and the pose of the camera marker nearest in time. Nothing is shown or scored. Writes luna/pic/{sequence}_{number}.png and luna/{sequence}.json"""
import sys,json,time,struct,urllib.request,urllib.error,threading,collections
from pathlib import Path
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H/'lib'));import os,apsw,numpy as np,cv2;REV=os.environ.get('REV','0')!='0'
REC={1:15737938,2:15744408,3:15744629,4:15745640,5:15745689,6:15745828,7:15745932,8:15746302,9:15746894};STEP=12.;B=1<<19
class File:
    def __init__(s,u):
        s.u=u;s.c=collections.OrderedDict();s.count=0
        for i in range(20):
            try:s.n=int(urllib.request.urlopen(urllib.request.Request(u,method='HEAD'),timeout=90).headers['Content-Length']);break
            except Exception:time.sleep(5+5*i)
    def block(s,i):
        if i in s.c:s.c.move_to_end(i);return s.c[i]
        for k in range(12):
            try:
                r=urllib.request.urlopen(urllib.request.Request(s.u,headers={'Range':f'bytes={i*B}-{min((i+1)*B,s.n)-1}'}),timeout=120);assert r.status==206;d=r.read();left=r.headers.get('x-ratelimit-remaining');break
            except urllib.error.HTTPError as e:
                if e.code not in (429,500,502,503,504):raise
                time.sleep(20)
            except Exception:time.sleep(5)
        s.count+=1;s.c[i]=d
        if len(s.c)>64:s.c.popitem(last=False)
        if left is not None and int(left)<15:time.sleep(12)
        return d
    def read(s,n,o):
        out=b''
        while n>0 and o<s.n:i=o//B;d=s.block(i)[o-i*B:o-i*B+n];out+=d;n-=len(d);o+=len(d)
        return out
class VFS(apsw.VFS):
    def __init__(s,f):s.f=f;super().__init__('web','')
    def xOpen(s,name,flags):return Handle(s.f)
    def xAccess(s,p,f):return False
    def xFullPathname(s,n):return n
class Handle:
    def __init__(s,f):s.f=f
    def xRead(s,n,o):return s.f.read(n,o)
    def xFileSize(s):return s.f.n
    def xLock(s,l):pass
    def xUnlock(s,l):pass
    def xCheckReservedLock(s):return False
    def xSectorSize(s):return 4096
    def xDeviceCharacteristics(s):return 0
    def xFileControl(s,o,p):return False
    def xClose(s):pass
    def xSync(s,f):pass
def text(d,o):n,=struct.unpack_from('<I',d,o);return d[o+4:o+4+n-1].decode(),o+4+n
def pose(d):
    o=12;_,o=text(d,o);o=(o-4+7)//8*8+4;return struct.unpack_from('<7d',d,o)
def picture(d):
    o=12;_,o=text(d,o);o=(o+3)//4*4;h,w=struct.unpack_from('<II',d,o);enc,o=text(d,o+8);big=d[o];o=(o+1+3)//4*4;step,n=struct.unpack_from('<II',d,o);x=np.frombuffer(d,'uint8',n,o+8).reshape(h,step)[:,:w*(step//w)].reshape(h,w,-1);return x[...,:3],enc
def run(q):
    f=File(f'https://zenodo.org/api/records/{REC[q]}/files/sequence_{q:02d}.db3/content');v=VFS(f);db=apsw.Connection('file:x.db3?immutable=1',flags=apsw.SQLITE_OPEN_READONLY|apsw.SQLITE_OPEN_URI,vfs='web');db.pragma('mmap_size',0);T={n:i for i,n in db.execute('select id,name from topics')};L=T['/leo01/zed2/left/image_rect_color'];M=T['/vrpn_mocap/ZED2_camera_marker/pose'];t0,=next(db.execute('select timestamp from messages order by timestamp limit 1'));t1,=next(db.execute('select timestamp from messages order by timestamp desc limit 1'));out=[];(H/'luna/pic').mkdir(parents=True,exist_ok=True);a=time.time()
    J=list(enumerate(np.arange(5,(t1-t0)/1e9-2,STEP)));tag='_b' if REV else ''
    for k,t in (J[::-1] if REV else J):
        if (H/f'luna/pic/{q:02d}_{k:03d}.png').exists():break          # met the program that comes from the other end
        want=int(t0+t*1e9);im=None;ps=[]
        for ts,i in db.execute('select timestamp,id from messages where timestamp>=? order by timestamp limit 400',(want,)):
            tp,=next(db.execute('select topic_id from messages where id=?',(i,)))
            if tp==L and im is None:x,e=picture(next(db.execute('select data from messages where id=?',(i,)))[0]);im=ts;cv2.imwrite(str(H/f'luna/pic/{q:02d}_{k:03d}.png'),x)
            elif tp==M:ps.append((ts,pose(next(db.execute('select data from messages where id=?',(i,)))[0])))
            if im is not None and any(p[0]>=im for p in ps):break
        if im is None or not ps:print(q,k,'nothing',flush=True);continue
        p=min(ps,key=lambda p:abs(p[0]-im));out.append(dict(k=k,t=(im-t0)/1e9,lag=(p[0]-im)/1e9,pose=p[1],encoding=e))
        if k%10==0:print(q,k,'%.1f of %.0f s'%(t,(t1-t0)/1e9),x.shape,e,[round(z,3) for z in p[1]],f.count,'requests',round(time.time()-a),flush=True);json.dump(out,open(H/f'luna/{q:02d}{tag}.json','w'))
    json.dump(out,open(H/f'luna/{q:02d}{tag}.json','w'));print(q,'done',len(out),f.count,round(time.time()-a),flush=True)
for q in sys.argv[1:]:run(int(q))
