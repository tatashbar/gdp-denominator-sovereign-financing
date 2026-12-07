"""Common G impulse in published ABRS, with one-quarter and trailing-four GDP.
Finite experiments, not a proof of infinite-horizon determinacy."""
import argparse, hashlib, inspect, json
import numpy as np
from scipy import linalg
import physical_abrs as w
from physical_abrs import a,sj,blocks,richpars_default
from sequence_jacobian import simple

@simple
def open_issue(Bgbar,dB):
    Bg=Bgbar+dB
    return Bg
@simple
def lag_market(Bgbar,Ybar,Y,pi):
    Bg=(Bgbar/Ybar)*Y(-1)/(1+pi)
    return Bg
@simple
def lag_face(Bgbar,Ybar,Y,pi,rbar,i):
    Bg=(Bgbar/Ybar)*Y(-1)/(1+pi)*(1+rbar)/(1+i)
    return Bg
@simple
def prior4_market(Bgbar,Ybar,Y,pi):
    D=(Y(-1)+Y(-2)/(1+pi(-1))+Y(-3)/((1+pi(-1))*(1+pi(-2)))+Y(-4)/((1+pi(-1))*(1+pi(-2))*(1+pi(-3))))/(4*(1+pi))
    Bg=(Bgbar/Ybar)*D
    return Bg
@simple
def prior4_face(Bgbar,Ybar,Y,pi,rbar,i):
    D=(Y(-1)+Y(-2)/(1+pi(-1))+Y(-3)/((1+pi(-1))*(1+pi(-2)))+Y(-4)/((1+pi(-1))*(1+pi(-2))*(1+pi(-3))))/(4*(1+pi))
    Bg=(Bgbar/Ybar)*D*(1+rbar)/(1+i)
    return Bg

OBS=['Bg','need','fund','goods_paper','goods_mkt','tax','r','i','pi','N','w','p','Y','K','B','A','pshare','asset_mkt','fisher','wnkpc']
UNKNOWN=['r','w','Y','pshare']; TARGET=['asset_mkt','fisher','wnkpc','fund']
RULES={'last_nominal_market':lag_market,'last_nominal_face':lag_face,
       'prior4_nominal_market':prior4_market,'prior4_nominal_face':prior4_face}
def outputs(T,J,x):
    return {o:w.arr(J,o,x) for o in OBS}
def closure(T,J,ss,name):
    A=ss['Bgbar']; R=1+ss['rbar']; Y0=ss['Ybar']; I=np.eye(T); L=np.diag(np.ones(T-1),-1)
    p=L@L; q=p@L
    if name.startswith('last'):
        F=L; B=I
    else:
        F=(L+p+q+q@L)/4
        B=(4*I+3*L+2*p+q)/4
    # At zero trend inflation P_(t-j)Y_(t-j)/P_t has derivative
    # L^j dY - Y0 sum_{r=0}^{j-1} L^r dpi, not merely L^j dY.
    z=1 if name.endswith('face') else 0
    X=outputs(T,J,'G'); H=outputs(T,J,'dB')
    dDen=lambda d:(A/Y0)*F@d['Y']-A*B@d['pi']-z*(A/R)*d['i']
    rhs=dDen(X); W=I-dDen(H)
    dB=linalg.solve(W,rhs)
    K={o:X[o]+H[o]@dB for o in OBS}
    assert max(abs(K['Bg']-dDen(K)).flat)<2e-8
    assert max(abs(K['need']-((R*L-I)@K['Bg']+A*K['r']+I)).flat)<2e-8
    assert max(abs(K['r']-(L@K['i']-R*K['pi'])).flat)<2e-8
    resource_derivative=float(max(abs(K['goods_paper']).flat))
    H0=K['pi'][0,0]
    m={o:float(K[o][0,0]) for o in ['Bg','need','tax','pi','Y','N','i','K']}
    m.update(dict(resource_derivative=resource_derivative, absolute_tail={str(j):float(np.linalg.norm(K['pi'][j:,0],ord=1)) for j in (12,24,48)},
            finite_smin=float(linalg.svdvals(W)[-1]),finite_Himpact=float(H0),
            real_denominator_impact=float(((A/Y0)*F@K['Y']-A*B@K['pi'])[0,0]),
            first12={o:K[o][:12,0].tolist() for o in ['Bg','need','pi','Y','tax','i']}))
    return K,m
def nonlinear(T,model,ss,name,linear):
    out={}
    for amp in [.001,.01]:
        G=np.zeros(T); G[0]=amp
        for rho in ['pulse','decaying']:
            if rho=='decaying': G=amp*.8**np.arange(T)
            irf=model.solve_impulse_nonlinear(ss,UNKNOWN,TARGET,{'G':G},outputs=OBS,
                           verbose=False,tol=4e-9,maxit=30)
            p={k:ss[k]+np.asarray(irf[k]) for k in OBS}
            Q=np.r_[0,np.cumsum(np.log1p(p['pi']))]; P=np.exp(Q)
            lag=lambda x,j:np.r_[np.full(j,ss[x]),p[x][:T-j]]
            # direct absolute nominal ledger reconstructed outside the simple block.
            rlag=lambda j:lag('Y',j)*np.r_[np.ones(j),P[1:T-j+1]]/P[1:]
            D=rlag(1) if name.startswith('last') else sum(rlag(j) for j in range(1,5))/4
            implied=ss['Bgbar']/ss['Ybar']*D
            if name.endswith('face'): implied*= (1+ss['rbar'])/(1+p['i'])
            errs=dict(issued=float(np.max(np.abs(implied-p['Bg']))),fiscal=float(np.max(np.abs(
               p['need']-((1+p['r'])*lag('Bg',1)-p['Bg']+(ss['G']+G))))),
               tax=float(np.max(np.abs(p['need']-p['tax']*p['w']*p['N']))),
               target=float(max(np.max(np.abs(irf[o])) for o in TARGET)),
               resource=float(np.max(np.abs(irf['goods_paper']))))
            assert max(errs.values())<3e-7,(name,errs)
            assert min(p['Y'])>0 and min(p['Bg']-p['B'])>0 and min(p['tax'])>0 and max(p['tax'])<1
            out[rho+str(amp)]={'impact':{o:float(irf[o][0]) for o in ['Bg','need','tax','pi','Y']},
                'linear_pi0':float((linear['pi']@G)[0]),'residuals':errs,'fund_floor':float(min(p['Bg']-p['B']))}
    return out
def main():
    p=argparse.ArgumentParser(); p.add_argument('--horizons',default='80,160,320,640')
    p.add_argument('--skip-nonlinear',action='store_true'); p.add_argument('--coarse',action='store_true')
    p.add_argument('--out',default='denominator_abrs.json'); args=p.parse_args()
    sm,ss,m,*_=a.dag()
    ss=richpars_default(sm,m,ss,None if args.coarse else 3)
    seed=sj.SteadyStateDict(ss.toplevel.copy(),ss.internals)
    seed.update(dict(Bgbar=ss['Bg'],Ybar=ss['Y'],rbar=ss['r'],dB=0.,pshare=ss['p']/ss['A']))
    base=sj.create_model(blocks(m,open_issue))
    direct={name:sj.create_model(blocks(m,cl)) for name,cl in RULES.items()}
    out={'source_sha256':hashlib.sha256(open(inspect.getfile(a),'rb').read()).hexdigest(),
         'model':{x:float(ss[x]) for x in ['Y','Bg','G','r','phi','K','p','A','B','nZ','nK','nA','nB']},'horizon':{}}
    for j,T in enumerate(int(x) for x in args.horizons.split(',')):
        w.CURRENT_T=T
        opts={'hh':{'h':1e-4,'twosided':True}}
        J=base.solve_jacobian(base.steady_state(seed),UNKNOWN,TARGET,['G','dB'],OBS,T=T,options=opts)
        out['horizon'][str(T)]={}
        for name in RULES:
            K,O=closure(T,J,ss=seed,name=name)
            out['horizon'][str(T)][name]=O
            if j==0 or T==320:
                J2=direct[name].solve_jacobian(direct[name].steady_state(seed),UNKNOWN,TARGET,['G'],OBS,T=T,options=opts)
                O['direct_transplant_error']=float(max(np.max(np.abs(K[o]-w.arr(J2,o,'G'))) for o in OBS))
                assert O['direct_transplant_error']<2e-7
            if j==0 and not args.skip_nonlinear:
                O['nonlinear']=nonlinear(T,direct[name],direct[name].steady_state(seed),name,K)
            print(T,name,O['pi'],O['Y'],O['Bg'],O['finite_smin'],flush=True)
            with open(args.out,'w') as f: json.dump(out,f,indent=2)
if __name__=='__main__':main()
