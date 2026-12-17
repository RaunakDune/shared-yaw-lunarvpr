"""Image-only boundary detector and relative yaw observations between adjacent photographs."""
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import gaussian_filter,median_filter
cv2.setNumThreads(1)
L=np.load('labels.npz')
folder=Path.home()/'apollo_bench/img'
sift=cv2.SIFT_create(nfeatures=2600,contrastThreshold=.008)
f=256/np.tan(np.deg2rad(24.5))
def extract(I):
    # Dark sky followed by a bright surface. Confidence needs an actual positive contrast.
    a=gaussian_filter(I.astype('f'),1.2)
    u=np.arange(512)
    dark=np.minimum(np.median(a[:10],0),70)
    target=dark+np.clip((np.median(a[300:460],axis=0)-dark)*.38,24,68)
    edge=np.argmax(a>target,0)
    delta=np.arange(-6,9)
    row=np.clip(edge[None,:]+delta[:,None],5,503)
    contrasts=a[row+3,u]-a[row-3,u]
    j=row[contrasts.argmax(0),u]
    x=(a[j+4,u]-a[j-4,u])
    w=np.clip((x-16)/65,0,1)*np.clip((edge-4)/6,0,1)
    y=median_filter(j,size=5)
    w*=np.exp(-((y-j)/3.)**2)
    return np.stack((y,w),axis=1)[16:496].reshape(96,5,2).mean(1)
def keypoints(I):
    k,d=sift.detectAndCompute(I,None)
    return np.array([x.pt for x in k]),d
photos=[]; desc=[]
for key in L['frame']:
    I=cv2.imread(str(folder/(key+'.png')),cv2.IMREAD_GRAYSCALE)
    assert I.shape==(512,512)
    photos.append(extract(I));desc.append(keypoints(I))
def rel(i,j):
    x,a=desc[i];y,b=desc[j]
    pairs=[(m.queryIdx,m.trainIdx) for m,n in cv2.BFMatcher().knnMatch(a,b,k=2) if m.distance<n.distance*.76]
    if not pairs:return 0,0
    a,b=np.array(pairs).T
    delta=np.rad2deg(np.arctan((x[a,0]-255.5)/f)-np.arctan((y[b,0]-255.5)/f))
    good=(abs(delta)>3)&(abs(delta)<45)&(abs(x[a,1]-y[b,1])<145)
    if not good.any():return 0,0
    delta=delta[good]
    near=abs(delta[:,None]-delta)<2.5
    best=near[near.sum(1).argmax()]
    return np.median(delta[best]),best.sum()
links=np.zeros((len(photos),2))
for i in range(len(links)-1):
    if L['pan'][i]==L['pan'][i+1]:links[i]=rel(i,i+1)
np.savez('observations.npz',edge=photos,links=links)
print('confidence quantiles',np.percentile(np.array(photos)[:,:,1].mean(1),[0,10,25,50,75,90,100]))
print('adjacent SIFT links with 6 matches',sum(links[:,1]>=6))
for k in dict.fromkeys(L['pan']):
    a=links[L['pan']==k]
    print(np.round(np.where(a[:,1]>=6,a[:,0],0)).astype(int))

