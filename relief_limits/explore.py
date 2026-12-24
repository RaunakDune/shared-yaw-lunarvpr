"""Self-contained visualization of the recorded simulation and Apollo diagnostics."""
from audit import read,json,Path
def make():
    rows=[r for r in read('spectrum') if int(r['region'])>=15]
    values={}
    for r in rows:
        key=r['camera']+r['region']+'_'+r['group']
        values.setdefault(key,[]).append(round(float(r['eigenvalue']),6))
    data=[values,read('stereo_summary')]
    html="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lunar relief observability</title>
<style>
body{margin:4% auto;max-width:850px;padding:0 20px;background:#111b2b;color:#eff6fc;font:16px/1.5 system-ui}
h1,h2{line-height:1.14} h2{font-size:21px} small,p{color:#bbcad8} section{background:#1a2a40;border-radius:14px;margin:20px 0;padding:20px}
select,input{accent-color:#ffbd6e;background:#283e57;color:white;font:inherit;border:0;border-radius:6px;margin:5px;padding:6px}
.row{display:grid;grid-template-columns:125px 1fr 70px;align-items:center;gap:9px;margin:12px 0;font-variant-numeric:tabular-nums}
.bar{height:15px;background:#72dbca;border-radius:3px}.line{background:#2e445c}
strong{color:#ffbd6e}label{display:inline-block;margin-right:12px}h1{font-size:35px}</style>
<small>SHARED-YAW &nbsp; / &nbsp; LUNAR PHOTOGRAMMETRY</small>
<h1>What can a short baseline reveal?</h1>
<section><h2>Relief sensitivity on Apollo camera tracks</h2>
<label>Mission<select id="mission"><option value="">All</option><option>15</option><option>16</option><option>17</option></select></label>
<label>Effective noise <input type="range" id="noise" min="1" max="8" value="1" step=".25"><strong id="factor"></strong></label>
<p>Median number of smooth 25 cm relief patterns above the assumed signal-to-noise threshold.</p><div id="relief"></div>
<small>These counts depend on the assumed error model. Measured residuals exceeded the nominal noise, and station recognition did not improve. Scaling all effective errors is an exploratory sensitivity check.</small></section>
<section><h2>How far apart should stereo cameras be?</h2>
<label>Range band<select id="band"><option value="2">2&ndash;10 m</option><option value="10">10&ndash;20 m</option><option value="20" selected>20&ndash;40 m</option><option value="40">40&ndash;80 m</option></select></label>
<label>Target error<select id="tol"><option value="two">2 m</option><option value="five">5 m</option></select></label>
<label>Camera poses<select id="pose"><option value="uncertain">Perturbed</option><option value="exact">Known</option></select></label>
<p>Fraction of simulated targets recovered within the selected horizontal range error, including failed observations.</p><div id="stereo"></div>
<small>Ideal matched targets in a centered rig with 49&deg; field of view. The simulation counts field exits and invalid disparities as failures. It assumes clear lines of sight and correct matches.</small></section>
<script>
const [modes,rows]=DATA, get=id=>document.getElementById(id);
function bar(name,v,limit,label){return '<div class="row"><span>'+name+'</span><div class="line"><div class="bar" style="width:'+100*v/limit+'%"></div></div><strong>'+label+'</strong></div>'}
function draw(){
let f=+get('noise').value;get('factor').textContent=f+'x';
get('relief').innerHTML=['known','prior','free'].map((c,i)=>{
let a=Object.keys(modes).filter(k=>k.startsWith(c+get('mission').value)).map(k=>modes[k].filter(x=>x>=16*f*f).length).sort((a,b)=>a-b);
let v=(a[a.length/2]+a[a.length/2-1])/2;return bar(['Known poses','Pose priors','Free poses'][i],v,30,v)}).join('');
get('stereo').innerHTML=rows.filter(r=>r.lo==get('band').value&&r.cameras==get('pose').value).map(r=>{let v=100*r[get('tol').value]/r.total;return bar(+r.baseline+' m',v,100,v.toFixed(1)+'%')}).join('')}
document.oninput=draw;draw()</script>"""
    Path('explore.html').write_bytes(html.replace('DATA',json.dumps(data,separators=(',',':'))).encode())
if __name__=='__main__':make()
