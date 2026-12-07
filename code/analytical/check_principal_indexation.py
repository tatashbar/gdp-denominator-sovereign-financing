"""Exact signs of the competing first-innovation equations for principal indexation."""
from fractions import Fraction as F
R=F(101,100); phi=F(3,2); a=F(4,5)
B=a*R-1; xp=1/phi; xm=B/(a*R)
res=lambda x: x*a*((R+1)-R*x)
assert -1<xm<0<xp<1 and res(xm)<0<res(xp)
for theta in [F(0),F(1,4),F(1,2),F(3,4),F(1)]:
    cm=B-a*R*theta*xm; cp=B-a*R*theta*xp
    assert cm==B*(1-theta) and cp<0
    if theta==1: assert cm==0 and res(xm)!=0
    else: assert cm<0 and -res(xm)/cm<0<-res(xp)/cp
print("Principal-indexation source compatibility signs passed.")
