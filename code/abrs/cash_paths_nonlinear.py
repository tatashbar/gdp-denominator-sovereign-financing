"""Audit approximate nonlinear finite branches with fixed-pound temporary remit."""
import argparse, contextlib, io, json, numpy as np
from scipy import linalg
from denominator_abrs import w,a,sj,blocks,richpars_default,open_issue,UNKNOWN,TARGET,OBS,outputs

p=argparse.ArgumentParser();p.add_argument('--T',type=int,default=80); p.add_argument('--K',default='4,8,16')
p.add_argument('--amp',type=float,default=.00025);p.add_argument('--tone',default='market,face');p.add_argument('--coarse',action='store_true');p.add_argument('--out',default='cash_paths_nonlinear.json')
z=p.parse_args();T=z.T;w.CURRENT_T=T
sm,s,m,*_=a.dag();s=richpars_default(sm,m,s,None if z.coarse else 3)
sd=sj.SteadyStateDict(s.toplevel.copy(),s.internals)
sd.update(dict(Bgbar=s['Bg'],Ybar=s['Y'],rbar=s['r'],dB=0.,pshare=s['p']/s['A']))
mdl=sj.create_model(blocks(m,open_issue));ss=mdl.steady_state(sd)
J=mdl.solve_jacobian(ss,UNKNOWN,TARGET,['G','dB'],OBS,T=T,options={'hh':{'h':1e-4,'twosided':True}})
G=z.amp*np.eye(1,T).ravel()
dy=outputs(T,J,'G'); db=outputs(T,J,'dB')
I=np.eye(T); lag=np.diag(np.ones(T-1),-1); A=ss['Bgbar']; Y0=sd['Ybar']; R=1+sd['rbar']
out={}
for K in map(int,z.K.split(',')):
    e=np.diag(np.r_[np.ones(K),np.zeros(T-K)]); f=(I-e)@lag;p=e@np.tri(T)+(I-e)
    for t in z.tone.split(','):
        zf=int(t=='face')
        linear=lambda u:(A/Y0)*f@u['Y']-A*p@u['pi']-zf*A/R*u['i']
        W=I-linear(db)
        x=linalg.solve(W,linear(dy)@G)
        report={'linear_pi':float((dy['pi']@G+db['pi']@x)[0]),'residuals':[]}
        inverse=linalg.inv(W); previous=None
        for j in range(16):
            with contextlib.redirect_stdout(io.StringIO()):
                irf=mdl.solve_impulse_nonlinear(ss,UNKNOWN,TARGET,{'G':G,'dB':x},
                      outputs=OBS,verbose=False,tol=2.5e-9,maxit=30)
            y=ss['Y']+np.asarray(irf['Y'])
            pie=np.asarray(irf['pi'])
            pi=ss['pi']+pie
            P=np.cumprod(1+pi)
            it=ss['i']+np.asarray(irf['i'])
            target=(A/Y0)*np.r_[Y0,y[:-1]]/(1+pi)
            target[:K]=A/P[:K]
            if zf: target*=R/(1+it)
            er=(A+x)-target
            err=float(np.max(np.abs(er)))
            report['residuals'].append(err)
            if err<1e-8:
                bg=A+x; rr=ss['r']+np.asarray(irf['r']); need=ss['need']+np.asarray(irf['need']); tax=ss['tax']+np.asarray(irf['tax'])
                wages=ss['w']+np.asarray(irf['w']); N=ss['N']+np.asarray(irf['N'])
                check=float(max(np.max(np.abs(need-((1+rr)*np.r_[A,bg[:-1]]-bg+ss['G']+G))),np.max(np.abs(need-tax*wages*N))))
                gf=np.max(np.abs(irf['goods_paper']))
                assert check<1e-7 and gf<3e-7 and min(y)>0 and min(bg-ss['B']-np.asarray(irf['B']))>0 and min(tax)>0 and max(tax)<1,(check,gf)
                report.update(pi0=float(pie[0]),Y0=float(irf['Y'][0]),tax0=float(irf['tax'][0]),cash_residual=check,resource_residual=float(gf))
                break
            if previous is not None:
                s1=x-previous[0]; y1=er-previous[1]
                slow=s1@inverse; denom=slow@y1
                if abs(denom)>1e-12*np.linalg.norm(slow)*np.linalg.norm(y1):
                    inverse+=np.outer(s1-inverse@y1,slow)/denom
            step=inverse@er
            previous=(x.copy(),er.copy());x=x-step
        out[f'{K}_{t}']=report
        print(K,t,report,flush=True)
        with open(z.out,'w') as v:json.dump({'T':T,'amplitude':z.amp,'outputs':out},v,indent=2)
