"""Summarize the available training manifests without publishing frame IDs."""
from pathlib import Path
import re,json,hashlib
from collections import Counter
root=Path.home()/'despina'
files=sorted((root/'runs/main/train_set').glob('meta_shard*.json'))
rows=[r for f in files for r in json.load(open(f))]
assert rows
missions=Counter(re.match('AS[0-9]+',r['stem']).group() if re.match('AS[0-9]+',r['stem']) else 'other' for r in rows)
record=dict(missions=missions,unique=len(set(r['stem'] for r in rows)),split=Counter(r['split'] for r in rows),
            hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files+list((root/'despina').glob('*.py'))})
print(missions,record['unique'],record['split'])
Path('catalog.json').write_text(json.dumps(record,indent=2,sort_keys=True))
