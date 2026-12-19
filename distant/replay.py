"""Serialize mission-specific station dimensions separately under the frozen scorer."""
import far
from far import np,csv
far.verify()
far.evaluate([1,3,5,7],'simulation')
for m in [15,16,17]:
    far.evaluate([m],f'work{m}')
items=[np.load(f'work{m}.npz') for m in [15,16,17]]
def store(k,a):
    if k in ['key','y']:return a
    axis=2 if k in ['Z','B'] else 1
    widths=[(0,0)]*a.ndim
    widths[axis]=(0,11-a.shape[axis])
    return np.pad(a,widths,constant_values=np.nan if k in ['U','Z','B'] else 0.)
np.savez_compressed('apollo.npz',**{k:np.concatenate([store(k,a[k]) for a in items]) for k in items[0].files})
with open('apollo.csv','w',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    for m in [15,16,17]:
        with open(f'work{m}.csv') as source:
            reader=csv.reader(source)
            header=next(reader)
            if m==15:writer.writerow(header)
            writer.writerows(reader)
