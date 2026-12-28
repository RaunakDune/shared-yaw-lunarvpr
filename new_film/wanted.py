"""Magazines and stretches of film taken on the surface, less the frames that earlier studies used.   python wanted.py      reads catalog.json, writes wanted.json and wanted.txt"""
import json,re
R=json.load(open("catalog.json"))
OK={11:{37:[],40:None},12:{46:['alsepoff','alsepdep','clsout1'],47:['tvtrbls','alsepoff','alsepdep','clsout1'],48:['trvhead','head_bench','sharp','halo','surveyor','clsout2'],49:None},
14:{64:None,67:None,68:None},15:{82:['trvsta9','sta9','sta10','rille','coreextract'],85:['elbow','sta2','alsepdep','sta6abv','sta6crtr'],86:['elbow','sta2','alsepdep','clsout1','sta6abv','sta6crtr','sta6a','spur'],87:['heatflow2'],88:['coreextract','clsout3'],90:['sta6a','spur','trvsta4'],92:['heatflow2','sta8','clsout2']},
16:{106:['sta11','house_rock','sta13'],107:['sta4','sta5','sta6','sta8','sta9'],108:['sta5','sta6','sta8','sta9'],109:['sta1','sta2'],110:['sta4','sta5'],113:['lrvdep','alsepoff','thumper'],114:['sta1','sta2','clsout1','sta10','clsout2'],115:['sta9','sta10'],116:['sta11','house_rock','sta13','sta10prime','vip'],117:['sta13','sta10prime','clsout3']},
17:{133:['sta4','sta5'],134:['alsepoff','sta1','sta9','clsout3'],135:['sta2'],136:['deepcore','sta1'],137:['sta2','sta4'],138:['sta2','sta3','outcam','trvsta3','trvsta4'],140:['sta6'],141:['sta6','sta7'],142:['sta7','sta8','sta9'],143:['sta9','clsout3'],145:['sta5'],146:['sta6','sta7','sta8','sta9'],147:['lrvdep','deepcore']}}
last={};out=[]
for x in R:
    m=x['mission'];mag=int(x['frame'].split('-')[1]);k=(m,mag)
    if x['page']:last[k]=x['page'].split('.',1)[1]
    x['where']=last.get(k)
    if mag in OK[m]:
        o=OK[m][mag]
        if (o is None or x['where'] in o) and x['where'] and not x['used']:out.append(x)
json.dump(R,open('catalog.json','w'));json.dump(out,open('wanted.json','w'));open('wanted.txt','w').write('\n'.join(x['frame'] for x in out)+'\n')
from collections import Counter
print(len(out),Counter(x['mission'] for x in out))
