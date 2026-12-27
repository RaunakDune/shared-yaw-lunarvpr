"""Azimuth and elevation of the Sun for every panorama from mission time and landing site. No photograph is read.  python sun.py EPHEMERIS_DIR     writes solar.csv
Times are those of the Apollo Lunar Surface Journal. The 52 known panoramas keep the values of ../orientation/solar.csv, from the same calculation."""
from skyfield.api import load,PlanetaryConstants,load_file
from datetime import datetime,timedelta,timezone
from pathlib import Path
import csv,sys
p=Path(sys.argv[1]);ts=load.timescale();eph=load_file(str(p/'de421.bsp'));pc=PlanetaryConstants()
for f in ('moon_080317.tf','pck00008.tpc'):pc.read_text(open(p/f,'rb'))
pc.read_binary(open(p/'moon_pa_de421_1900-2050.bpc','rb'));frame=pc.build_frame_named('MOON_ME_DE421')
SITE={11:(.67416,23.47314),12:(-3.0128,-23.4219),14:(-3.64589,-17.47194),15:(26.1322,3.6339),17:(20.1908,30.7717)}
START={11:'1969-07-16T13:32:00',12:'1969-11-14T16:22:00',14:'1971-01-31T21:03:02',15:'1971-07-26T13:34:00',17:'1972-12-07T02:53:00'}
def sun(m,get):h,i,s=map(int,get.split(':'));t=datetime.fromisoformat(START[m])+timedelta(hours=h,minutes=i,seconds=s);alt,az,_=(eph['moon']+pc.build_latlon_degrees(frame,*SITE[m])).at(ts.from_datetime(t.replace(tzinfo=timezone.utc))).observe(eph['sun']).apparent().altaz();return az.degrees,alt.degrees
with open('solar.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['panorama','mission','get','azimuth','elevation'])
    for r in csv.DictReader(open('times.csv')):a,e=sun(int(r['mission']),r['get']);w.writerow([r['panorama'],r['mission'],r['get'],round(a,2),round(e,2)]);print(r['mission'],r['name'],r['get'],round(a,2),round(e,2))
