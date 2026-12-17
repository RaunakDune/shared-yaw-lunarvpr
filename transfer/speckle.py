"""Sensitivity of generated views to small bright or dark image features."""
import cv2,numpy as np,sys
sys.path.insert(0,'../apollo16')
from calibrate import extract
from solver_api import run
edges=np.stack([extract(cv2.medianBlur(cv2.imread(f'v{k}_{j:02d}.png',0),7)) for k in range(2) for j in range(12)])
T=np.load('synthetic.npz')['map_same']
a=run(T[:,:,None],edges,256/np.tan(np.deg2rad(24.5)))
np.savez_compressed('filtered.npz',edges=edges,joint=a[...,0].max(2))
