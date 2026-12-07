"""Exact rational sign and root checks for equally aged GDP-vintage alternatives."""
import sympy as s
x=s.Symbol("x")
R=s.Rational(101,100); a=s.Rational(9,10); phi=s.Rational(3,2)
def check(Q):
    return s.Poly(phi*x-1+a*(x-1)*(R*phi*x-R+(1-R*x)*Q),x)
even=check(1+x); odd=check(1+(x+x*x)/2)
trailing=check(1+3*x/4+x*x/2+x**3/4)
for p in (even,trailing):
    assert p.eval(-1)>0 and p.eval(0)<0 and p.eval(1)>0
    for lo,hi in [(-1,0),(0,1)]:
        assert p.count_roots(lo,hi)==1
assert even.count_roots(-1,1)==2 and even.count_roots(1,10)==1
for p in (odd,trailing):
    bounds=p.intervals(eps=s.Rational(1,10000))
    intervals=[(l,r) for (l,r),mult in bounds for _ in range(mult)]
    real_product_max=s.prod(max(abs(lo),abs(hi)) for lo,hi in intervals)
    assert p.degree()-len(intervals)==2
    assert abs(p.TC()/p.LC())>real_product_max  # conjugate pair product > 1
    print("Exact real intervals:",intervals)
assert odd.count_roots(-1,1)==1
print("Exact sign/isolation and conjugate moduli checks passed.")
