"""Archive three checksums and a small profile subset for CPU verification."""
from pathlib import Path
import numpy as np,hashlib
data={}
for m in [15,16,17]:
    src=Path(f'photo{m}.npz')
    data[str(m)]=np.load(src)['bank'][0,0]
    assert hashlib.sha256(src.read_bytes()).hexdigest() in Path('maps.sha256').read_text()
np.savez_compressed('samples.npz',**data)
