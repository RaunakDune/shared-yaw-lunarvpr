"""Post-evaluation sampling check, plus controls that ignore partner information."""
from evaluate_graph import *
verify()
cfg=json.load(open('config.json'))
weight=cfg['weight']
d=np.genfromtxt('apollo.csv',delimiter=',',names=True)
archive=np.load('apollo.npz')
rng=np.random.default_rng(40927)

def importance(U,E,Z,n):
    # Independent proposals with tails from the uncoupled pose distributions.
    q=.90*normalize(Z)+.10*normalize(U)
    samples=np.stack([rng.choice(len(a),size=n,p=a) for a in q])
    score=np.zeros(n)
    for i,k in enumerate(samples):score+=U[i,k]-np.log(q[i,k])
    for (i,j),K in E.items():score+=weight*K[0,samples[i],samples[j]]
    w=normalize(score)
    return np.stack([np.bincount(k//5,weights=w,minlength=q.shape[1]//5) for k in samples]),1/(w@w)

results=[]
for m in [15,16,17]:
    U=archive[f'unary{m}']
    Z=archive[f'belief{m}']
    E=dict(zip(map(tuple,archive[f'edges{m}']),archive[f'potential{m}']))
    prob=normalize(marginal(Z))
    y=d[d['region']==m]['station'].astype(int)
    # One pass from a flat partner distribution instead of its image evidence.
    msg=beliefs(np.zeros_like(U),E,weight,single=True)[0]
    flat=marginal(U+msg)
    estimates=[];ess=[]
    for _ in range(4):
        p0,n=importance(U,E,Z,100000)
        estimates.append(p0);ess.append(n)
    p0=np.mean(estimates,0)
    print(m,'minimum ESS /100k',round(min(ess)),'max probability difference',np.max(abs(prob-p0)),
          'decisions changed',sum(prob.argmax(1)!=p0.argmax(1)),
          'flat partner hits',sum(flat.argmax(1)==y),'vs full differences',sum(flat.argmax(1)!=prob.argmax(1)))
    for j,k in enumerate(prob.argmax(1)):
        results.append([m,j,y[j],k,prob[j,k],p0[j,k],np.std(np.array(estimates)[:,j,k]),p0[j].argmax(),flat[j].argmax()])
with open('validation.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['region','group','station','full','belief','sampled_probability','between_run_sd','sampled_choice','uniform_partner'])
    w.writerows(results)
