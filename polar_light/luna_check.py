import json
from pathlib import Path
for q in range(1,10):
    a={r['k'] for n in (f'{q:02d}.json',f'{q:02d}_b.json') if Path('luna',n).exists() for r in json.loads(Path('luna',n).read_text())};b={int(p.stem[3:]) for p in Path('luna/pic').glob(f'{q:02d}_*.png')};print(q,len(a),len(b),'pictures without pose',sorted(b-a),'missing',sorted(set(range(max(b)+1))-b))
