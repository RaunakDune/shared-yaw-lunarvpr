"""Exploratory equal-coverage comparisons within each mission."""
from calibrate_confidence import real,loo,evaluate,np
import csv
with open('coverage.csv','w',newline='') as f:
    writer=csv.writer(f,lineterminator=chr(10))
    writer.writerow(['mission','percent','selected','previous margin','full margin','full probability','calibrated probability'])
    for i,((x,y),b) in enumerate(zip(real,loo)):
        m=15+i
        if m==15:
            old=np.load('../TerrainPose/rankings.npz')['merged']
            vis=np.load('../TerrainPose/observations.npz')['edge'][:,:,1].mean(1)
        else:
            d=np.load(f'../apollo{m}/validation.npz')
            old,vis=d['nominal'].copy(),d['nominal_vis'].copy()
            old[d['has']]=d['film']
            vis[d['has']]=d['film_vis']
        def margin(z):
            ordered=np.sort(z,1)
            return ordered[:,-1]-ordered[:,-2]
        hit=(old.argmax(1)==y)&(vis>=.1)&(margin(old)>0)
        new=(x.argmax(1)==y)&(margin(x)>0)
        metrics=[(np.where(vis>=.1,margin(old),-1),hit),(margin(x),new),
                 (evaluate((x,y),1)[:,2],new),(evaluate((x,y),b)[:,2],new)]
        for percent in [5,10,20,25,50,75,100]:
            n=round(len(x)*percent/100)
            row=[m,percent,n]
            for scores,labels in metrics:
                # Fractional expectation if several frames tie at cutoff.
                cutoff=np.sort(scores)[-n]
                high=scores>cutoff
                row.append(round(labels[high].sum()+(n-high.sum())*labels[scores==cutoff].mean(),3))
            writer.writerow(row)
            if percent in [10,25,50,100]:print(row)
        sel=evaluate((x,y),b)[:,2]>.9
        print(m,'calibrated >.9',new[sel].sum(),'of',sel.sum(),'station counts',np.bincount(y[sel],minlength=x.shape[1]))
