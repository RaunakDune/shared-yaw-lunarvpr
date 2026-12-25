"""Compute directions from time alone in a common mission frame. Run with Skyfield on Joshi."""
from skyfield.api import load,PlanetaryConstants,load_file
from datetime import datetime,timedelta,timezone
import csv,numpy as np
from pathlib import Path
p=Path.home()/'apollo_bench/eph'
ts=load.timescale()
eph=load_file(str(p/'de421.bsp'))
pc=PlanetaryConstants()
for f in ['moon_080317.tf','pck00008.tpc']:pc.read_text(open(p/f,'rb'))
pc.read_binary(open(p/'moon_pa_de421_1900-2050.bpc','rb'))
frame=pc.build_frame_named('MOON_ME_DE421')
sites={15:(26.1322,3.6339),16:(-8.9734,15.5011),17:(20.1908,30.7717)}
epoch={15:'1971-07-26T13:34:00',16:'1972-04-16T17:54:00',17:'1972-12-07T02:53:00'}
events={15:[('1971-07-30T22:16:29',95.7,12.),('1971-08-02T17:11:23',115.3,41.4)],
        16:[('1972-04-21T02:23:35',86.,14.8),('1972-04-24T01:25:47',76.6,50.)],
        17:[('1972-12-11T19:54:57',95.9,13.3),('1972-12-14T22:54:37',115.1,47.8)]}
def sun(m,t):
    site=pc.build_latlon_degrees(frame,*sites[m])
    obs=eph['moon']+site
    alt,az,_=obs.at(ts.from_datetime(t.replace(tzinfo=timezone.utc))).observe(eph['sun']).apparent().altaz()
    return az.degrees,alt.degrees
with open('check.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['mission','utc','az','el','NASA_az','NASA_el'])
    for m in sites:
        for t,a,h in events[m]:
            angles=sun(m,datetime.fromisoformat(t))
            w.writerow([m,t,*angles,a,h]);print(m,t,angles,a,h)
with open('solar.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['mission','group','get','utc','az','el'])
    for row in csv.DictReader(open('times.csv')):
        m=int(row['mission'])
        h,i,s=map(int,row['get'].split(':'))
        t=datetime.fromisoformat(epoch[m])+timedelta(hours=h,minutes=i,seconds=s)
        w.writerow([m,row['group'],row['get'],t.isoformat(),*sun(m,t)])
