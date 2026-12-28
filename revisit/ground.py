"""Ground of ../hidden_ground with the blocks of this study.   python ground.py BLOCK...   writes terr/block{b}_*.npy"""
import os
from pathlib import Path
_H=Path(__file__).resolve().parent;_HG=Path(os.environ.get('HG',_H.parent/'hidden_ground')).resolve();exec(compile((_HG/'ground.py').read_text().replace("os.environ.get('FLAT',HERE.parent/'flat_sites')","os.environ.get('FLAT',_HG.parent/'flat_sites')").replace("os.environ.get('POLE',HERE.parent/'south_pole')","os.environ.get('POLE',_HG.parent/'south_pole')"),'ground','exec'))
