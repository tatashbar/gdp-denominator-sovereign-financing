"""Minimal unmodified SSJ two-asset blocks + audited physical budget/fund closure.
The household, production, portfolio and monetary blocks come from PyPI sequence-jacobian==1.0.0.
"""
import numpy as np
import sequence_jacobian as sj
from sequence_jacobian import simple
from sequence_jacobian.examples import two_asset as a

@simple
def actual_fiscal(r,w,N,G,Bg):
    need=(1+r)*Bg(-1)-Bg+G
    tax=need/(w*N)
    return tax,need

@simple
def fund_actual(p,A,pshare):
    fund=p-pshare*A
    return fund

@simple
def goods_from_paper(C,I,G,CHI,psip,omega,B,Y):
    goods_paper=C+I+G+CHI+psip+omega*B(-1)-Y
    return goods_paper

def blocks(model,closure):
    return [b for b in model.blocks if b.name not in {'fiscal','share_value'}]+[actual_fiscal,closure,goods_from_paper,fund_actual]

def arr(G,k,j):
    v=G.get(k,{}).get(j)
    if v is None:return np.zeros((CURRENT_T,CURRENT_T))
    return v.matrix(CURRENT_T) if hasattr(v,'matrix') else np.asarray(v)

def richpars_default(ss_model, model, ss, nZ=None):
    if nZ is None:return ss
    c=ss.toplevel.copy()
    c.update(dict(nZ=nZ,nB=50,nA=70,nK=50,bmax=50,amax=4000,kmax=1))
    y=ss_model.solve_steady_state(c,dict(beta=.976,chi1=6.5),dict(asset_mkt=0.,B='Bh'),solver='broyden_custom')
    return model.steady_state(y)
