"""train_pl.py with the pictures of close ground from another folder.   BOX=still python train_box.py OUT.pt STEPS"""
import os
from pathlib import Path
s=(Path(__file__).resolve().parent/'train_pl.py').read_text();assert s.count("(H/'train')")==1;exec(compile(s.replace("(H/'train')","(H/os.environ['BOX'])"),'train_pl.py','exec'))
