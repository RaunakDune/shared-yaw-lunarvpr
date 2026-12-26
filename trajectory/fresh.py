"""Run from dense/ on Joshi. Same rendering code with fresh locations and seeds."""
from pathlib import Path
s=Path('../persistent/render.py').read_text()
s=s.replace("out=Path('../persistent')","out=Path('../trajectory')")
s=s.replace('def setup(m):','blocks.extend([(-86,21),(-86,115),(-86,191),(-86,318)])\ndef setup(m):')
exec(compile(s,'fresh-render','exec'))
