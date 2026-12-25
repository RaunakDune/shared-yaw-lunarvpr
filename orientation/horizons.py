"""Independent NASA/JPL Horizons topocentric check of every panorama time."""
import urllib.request,urllib.parse,csv,json,datetime as dt
from pathlib import Path
coords={15:'3.6339,26.1322,0',16:'15.5011,-8.9734,0',17:'30.7717,20.1908,0'}
for m,c in coords.items():
    rows=[x for x in csv.DictReader(open('solar.csv')) if int(x['mission'])==m]
    t=sorted(set(r['utc'] for r in rows))
    args=dict(COMMAND='10',CENTER='coord@301',COORD_TYPE='GEODETIC',SITE_COORD=c,EPHEM_TYPE='OBSERVER',
        QUANTITIES='4',CSV_FORMAT='YES',TIME_DIGITS='SECONDS',OBJ_DATA='NO',ANG_FORMAT='DEG',TLIST_TYPE='CAL')
    params={k:"'"+v+"'" for k,v in args.items()}
    params['TLIST']=' '.join("'"+s.replace('T',' ')+"'" for s in t)
    url='https://ssd.jpl.nasa.gov/api/horizons.api?'+urllib.parse.urlencode(params)
    f=Path(f'horizons{m}.txt')
    if not f.exists():
        result=json.load(urllib.request.urlopen(url,timeout=25))
        if 'error' in result:raise ValueError(result['error'][:400])
        f.write_bytes(result['result'].encode())
    lines=f.read_text().split('$$SOE')[1].split('$$EOE')[0].strip().splitlines()
    assert len(t)==len(lines)
    for line,s in zip(lines,t):
        fields=line.split(',')
        assert dt.datetime.strptime(fields[0].strip(),'%Y-%b-%d %H:%M:%S.%f').isoformat()==s
        az,el=map(float,fields[3:5])
        row=next(r for r in rows if r['utc']==s)
        assert max(abs(az-float(row['az'])),abs(el-float(row['el'])))<.1
    print(m,len(lines),lines[0])
