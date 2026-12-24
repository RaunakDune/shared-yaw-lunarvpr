from evaluate_limits import *
def read(file):
    with open(file+'.csv') as f:return list(csv.DictReader(f))
def audit():
    verify()
    cfg=json.load(open('config.json'))
    for k,v in fit().items():np.testing.assert_allclose(v,cfg[k],atol=1e-7)
    p=read('panoramas');d=read('decisions');wave=read('wavelength')
    def sub(records,k,val):return [r for r in records if r[k]==val and int(r['region']) in ms]
    def med(a,k):return np.median([float(r[k]) for r in a])
    def avg(a,k):return np.mean([float(r[k]) for r in a])
    summary=[];hits=[]
    for ms in [test,[15],[16],[17],real]:
        for mode in ['known','prior','free']:
            a=sub(p,'camera',mode)
            assert len(a)==sum([12 if m<8 else [14,16,22][m-15] for m in ms])
            row=dict(regions='-'.join(map(str,ms)),camera=mode,panoramas=len(a),tracks=sum(int(r['tracks']) for r in a),
                **{k:med(a,k) for k in ['median_range','median_span','modes25','modes50','modes100','bits25','upper','nearest']},
                null=sum(int(r['modes25'])==0 for r in a),correct_map=sum(float(r['true_score'])>float(r['reflected']) for r in a))
            summary.append(row)
            print(*[round(x,3) if isinstance(x,float) else x for x in row.values()])
        for k in dict.fromkeys(r['method'] for r in d):
            a=sub(d,'method',k)
            hits.append(dict(regions='-'.join(map(str,ms)),method=k,hits=sum(int(r['hit']) for r in a),
                     ties=sum(int(r['pred'])<0 for r in a),bits=avg(a,'bits'),brier=avg(a,'brier')))
    save('summary',summary);save('station',hits)
    for k in dict.fromkeys(r['method'] for r in d):
        a=[r for r in hits if r['method']==k]
        print(k,[v['hits'] for v in a],round(a[-1]['bits'],4))
    for mode in ['known','prior','free']:
        a=sub(wave,'camera',mode)
        print(mode,[(w,round(med([r for r in a if int(r['wavelength'])==w],'snr2'),3)) for w in [4,8,16,32,64,128]])
    for control in ['exact','uncertain']:
        for lo in [2,10,20,40]:
            z=[r for r in read('stereo_summary') if int(r['lo'])==lo and r['cameras']==control]
            print(control,lo,[round(100*int(r['two'])/int(r['total']),1) for r in z])
    for k in ['plane','zero']:print(k,max(float(r[k]) for r in read('nulls')))
    for m in test+real:
        s=data(m)[0]
        A,B,y,*_=design(s,cfg)
        I=eliminate(A,B,y)
        H=np.eye(B.shape[1])+B.T@B
        np.testing.assert_allclose(I['prior'][0],A.T@A-(A.T@B)@np.linalg.solve(H,B.T@A),atol=1e-7)
        for i,j in [('known','prior'),('prior','free')]:
            assert np.linalg.eigvalsh(I[i][0]-I[j][0]).min()>-1e-7
if __name__=='__main__':audit()
