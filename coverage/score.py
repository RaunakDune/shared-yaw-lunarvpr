from learn import *
@torch.no_grad()
def run(m,net):
    data=bank(m)
    X,G,M,R,C,d=data
    S=len(G)//120
    if m<15:
        p=d['pose'].reshape(-1,3)
        pose=p+np.random.default_rng(19021+m).normal(0,[3,2,2],p.shape)
        P=gpu(np.c_[np.ones(len(X)),pose])[:,None,None].expand(-1,S,1,-1)
        focal=torch.full_like(P[:,0,0,0],f0)
        group=np.arange(len(X)).reshape(-1,12)
    else:
        a=np.load(f'../marginal/input{m}.npz')
        P,focal=gpu(a['P']),gpu(a['f'])
        group=groups(m)
    assert len(P)==len(X) and P.shape[1]==S
    A=net(G);B=net(X)
    def match(j,f,r):
        src,dst=A[j],B[f]
        sim=(src@dst[:,None].transpose(2,3)).amax(1)/.065
        prob=net.visible(unit(src.mean(1)),dst,r,sim).sigmoid()
        v,k=sim.log_softmax(2).topk(8,2)
        return prob,v.exp(),k
    h=torch.arange(256,device='cuda')
    sparse=h%4==h//16%4
    out=dict(order=np.concatenate(group),P=P.cpu().numpy())
    if m<15:
        f,j,r,v,t=labels(data)
        prob,_,k=match(j,f,r)
        visible=v&(r<100)
        good=visible&(k==t[:,:,None]).any(2)
        out['truth']=d['center'].reshape(-1,12,3)[:,0,[0,2]]
        for name,mask in [('visible',visible),('correct',good),('eligible',(r>4)&(r<100))]:
            for tag,sel in [('dense',mask),('sparse',mask&sparse),('equal',mask&(h%5==(f*0+torch.arange(len(f),device='cuda')%5)[:,None]))]:
                out[name+tag]=sel.reshape(-1,12,5,256).sum((1,3)).cpu().numpy()
        out['quality']=torch.stack([prob,good.float()],2)[(r>4)&(r<100)].cpu().numpy()
    K=P.shape[2]
    ids=torch.arange(len(X)*S*K*5,device='cuda')
    scores=[]
    for i in ids.split(128):
        f=i//(S*K*5)
        p=P.reshape(-1,4)[i//5,1:]
        j=(i//(K*5)%S*5+i%5)*24+(p[:,0]/15).round().long()%24
        r=R[j]
        u,z=project(M[j],torch.zeros_like(p),p,focal[f])
        mask=(r>4)&(r<100)&(u.abs().amax(2)<240)&(z>1)
        prob,w,k=match(j,f,r)
        diff=pixels()[k]-u[:,:,None]
        def score(d,weight,sel,matches=w):
            mass=(matches*torch.exp(-.5*d.square().sum(3)/32**2)).sum(2)
            a=weight*sel
            return (a*torch.log1p(mass/.025)).sum(1)/(a.sum(1)+2)
        weight=(prob/.05).clamp(.05,5)
        scores.append(torch.stack([score(diff,weight,mask),score(diff,1.,mask),
                      score(diff,weight,mask&sparse),score(pixels()[k.roll(73,1)]-u[:,:,None],weight,mask,w.roll(73,1)),score(diff,weight,mask&(h%5==(i%5)[:,None]))],1))
    out['scores']=torch.cat(scores).reshape(len(X),S,K,5,5).cpu().numpy()
    assert all(np.isfinite(a).all() for a in out.values())
    np.savez_compressed(f'result{m}.npz',**out)
    print(m,out['scores'].shape)

if __name__=='__main__':
    net=Net().cuda()
    net.load_state_dict(torch.load('model.pt',weights_only=True))
    for m in ([7,9] if sys.argv[1]=='fit' else [2,4,6,8,10,11,15,16,17]):run(m,net.eval())
