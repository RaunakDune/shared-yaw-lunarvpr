from pathlib import Path
import hashlib
def verify():
    for row in Path('freeze.sha256').read_text().splitlines():
        h,name=row.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
