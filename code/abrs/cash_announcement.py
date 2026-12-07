"""ABRS dates of a previously announced nominal proceeds plan, self-contained using transplant run.py."""
import argparse, json
import numpy as np
from scipy import linalg
from denominator_abrs import w,a,sj,blocks,richpars_default,open_issue,UNKNOWN,TARGET,OBS,outputs,closure

def main():
    p=argparse.ArgumentParser();p.add_argument('--T',type=int,default=160);p.add_argument('--coarse',action='store_true')
    p.add_argument('--out',default='cash_announcement.json');p.add_argument('--windows',default='0,1,2,4,8,16');arg=p.parse_args()
    T=arg.T; w.CURRENT_T=T
    sm,ss,m,*_=a.dag();ss=richpars_default(sm,m,ss,None if arg.coarse else 3)
    sd=sj.SteadyStateDict(ss.toplevel.copy(),ss.internals)
    sd.update(dict(Bgbar=ss['Bg'],Ybar=ss['Y'],rbar=ss['r'],dB=0.,pshare=ss['p']/ss['A']))
    mdl=sj.create_model(blocks(m,open_issue))
    J=mdl.solve_jacobian(mdl.steady_state(sd),UNKNOWN,TARGET,['G','dB'],OBS,T=T,options={'hh':{'h':1e-4,'twosided':True}})
    dy=outputs(T,J,'G'); db=outputs(T,J,'dB')
    I=np.eye(T); L=np.diag(np.ones(T-1),-1)
    A=sd['Bgbar']; R=1+sd['rbar']; Y0=sd['Ybar']
    cum=np.tri(T)
    horizon={}
    for tone in ['market','face']:
        opts={k:closure(T,J,sd,'last_nominal_'+tone)[0][k] for k in ['Bg','pi','Y','tax']}
        z=int(tone=='face')
        baseline=lambda x:A/Y0*L@x['Y']-A*x['pi']-z*(A/R)*x['i']
        W0=I-baseline(db); B0=linalg.solve(W0,baseline(dy))
        base={o:dy[o]+db[o]@B0 for o in OBS}
        for K in map(int,arg.windows.split(',')):
            selector=np.diag(np.r_[np.ones(K),np.zeros(T-K)])
            f=(I-selector)@L
            p=selector@cum+(I-selector)
            def reaction(x):return A/Y0*f@x['Y']-A*p@x['pi']-z*(A/R)*x['i']
            W=I-reaction(db); G=reaction(dy); dB=linalg.solve(W,G)
            known={o:dy[o]+db[o]@dB for o in OBS}
            check=float(max(np.max(np.abs(known['Bg']-reaction(known))),np.max(np.abs(
                known['need']-((R*L-I)@known['Bg']+A*known['r']+I)))))
            assert check<5e-8
            if K:
                S=linalg.solve(W0,I[:,:K]); ys={o:db[o]@S for o in OBS}
                correction=lambda x:(reaction(x)-baseline(x))[:K]
                Q=np.eye(K)-correction(ys)
                ext=linalg.solve(Q,correction(base))
                headerr=float(np.max(np.abs(dB-B0-S@ext))); assert headerr<1e-8,headerr
                headmin=float(linalg.svdvals(Q)[-1]); headdet=float(linalg.det(Q))
            else:headerr=0.;headmin=1.;headdet=1.
            mismatch=float(max(np.max(np.abs(known[k]-v)) for k,v in opts.items()))
            if K<=1:assert mismatch<1e-11,mismatch
            row={o:float(known[o][0,0]) for o in ['Bg','tax','pi','Y','need']}
            row.update(headerr=headerr,headmin=headmin,headdet=headdet,wmin=float(linalg.svdvals(W)[-1]),terminal_pi=float(np.max(np.abs(known['pi'][-8:,0]))),
                       difference_to_nominal_lag=mismatch,physical_cash_error=check)
            horizon[str(K)+tone]=row;print(tone,K,row,flush=True)
    with open(arg.out,'w') as f:json.dump({'T':T,'grid':[int(ss[k]) for k in ['nZ','nB','nA','nK']],'table':horizon},f,indent=2)
if __name__=='__main__':main()
