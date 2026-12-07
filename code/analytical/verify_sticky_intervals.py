"""Exact rational signs of ordinary-sticky TANK polynomials."""
from fractions import Fraction as Q
R=Q(101,100); phi=Q(3,2); B=1/R
h=Q(9,10); w=Q(19,20); C=Q(9,10); A=Q(4,25); Cs=(1-h)*C
M=1+1/C
Aw=2*h*w/(1+w/C)
a=A/(1+w/C)/Cs
ky=(1-M*Aw)/Cs
def pp(s,lag,face):
    alpha=lag+phi*face
    J={-2:-a*R,-1:a*(R+1),0:-ky-a,1:ky} if lag else {-1:-a*R,0:-ky+a*(R+1),1:ky-a}
    rl=R*(phi-alpha);rc=alpha-R
    base={-1:a*rl,0:phi-a*rl+a*rc,1:-1-a*rc}
    return [base.get(i,0)-s*J.get(i,0)+s*B*J.get(i-1,0) for i in range(-1-lag,3)]
def E(p,x):
    return sum(y*x**i for i,y in enumerate(p))
brackets={
  (0,0):[(.08,.45),(.48,.9),(1.07,1.20)],
  (0,1):[(.07,.16),(.59,.93),(1.07,1.20)],
  (1,0):[(-.55,-.30),(.20,.43),(.53,.94),(1.05,1.22)],
  (1,1):[(-.55,-.30),(.20,.43),(.53,.94),(1.05,1.22)],
}
for (lag,face),intervals in brackets.items():
    signs=[]
    for l,r in intervals:
        l=Q(str(l));r=Q(str(r))
        shape=[(E(pp(s,lag,face),l)>0,E(pp(s,lag,face),r)>0) for s in [Q(1),Q(4)]]
        assert shape[0]==shape[1] and shape[0][0]!=shape[0][1]
        signs.append(tuple('+' if h else '-' for h in shape[0]))
    assert len(intervals)==2+1+lag and [l<1 and r<1 for l,r in intervals].count(True)==lag+2
    print(lag,face,intervals,signs)
print('All endpoint signs certified in exact rational arithmetic: PASS')
