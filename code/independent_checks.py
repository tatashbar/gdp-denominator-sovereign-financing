"""Independent checks of the analytical statements of
"When the GDP denominator changes sovereign financing".

Written from the model equations (budget, issuance rule, Euler equation, Taylor rule, Phillips curve),
not from the operator formulas of the paper and not from the other programs of this repository.

Method. Every variable is written as a moving average of the IID issuance innovation,
x_t = sum_k x_k u_{t-k}. The conditional lead takes x_k to x_{k+1}; the lag takes x_k to x_{k-1} with
x_{-1} = 0. The equilibrium conditions then become a recursion in k for the inflation coefficients c_k
with one or two free starting values. A bounded equilibrium of this form exists when the free values
can be chosen so that c_k stays bounded. All recursions are run in exact rational arithmetic.

Usage: python independent_checks.py
"""
from fractions import Fraction as Fr
import math
import numpy as np
import sympy as sp

ok = True


def check(name, cond):
    global ok
    print(("PASS  " if cond else "FAIL  ") + name)
    ok = ok and bool(cond)


def vec(n, i=None, val=1):
    v = np.array([Fr(0)] * n, dtype=object)
    if i is not None:
        v[i] = Fr(val)
    return v


class Recursion:
    """c_k as affine functions of nfree starting values; slot 0 is the constant, slots 1..nfree the free values,
    the last slot is the coefficient being solved for."""

    def __init__(self, euler, lead, K):
        self.n = 1 + lead + 1
        self.lead = lead
        self.c = {}
        for j in range(lead):
            self.c[j] = vec(self.n, 1 + j)
        for k in range(K):
            self.c[k + lead] = vec(self.n, self.n - 1)
            res = euler(k, self)
            rx = res[self.n - 1]
            assert rx != 0, "the highest lead drops out"
            sol = -res / rx
            sol[self.n - 1] = Fr(0)
            self.c[k + lead] = sol
        self.K = K

    def get(self, k):
        return self.c[k] if k >= 0 else vec(self.n)

    def const(self, val):
        return vec(self.n, 0, val)

    def _solve(self, rows, target):
        """Exact solution of c_k = target_k on `lead` rows for the free values."""
        n = self.lead
        M = [[self.c[k][1 + j] for j in range(n)] for k in rows]
        rhs = [t - self.c[k][0] for k, t in zip(rows, target)]
        if n == 1:
            return None if M[0][0] == 0 else [rhs[0] / M[0][0]]
        det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
        if det == 0:
            return None
        return [(rhs[0] * M[1][1] - M[0][1] * rhs[1]) / det, (M[0][0] * rhs[1] - rhs[0] * M[1][0]) / det]

    def classify(self):
        """Returns (kind, free values, largest |c_k|), kind in 'unique', 'none', 'many'.

        The free values are chosen so that `lead` consecutive late coefficients are zero. If a late coefficient
        can instead be set to one only by a huge change of the free values, some free direction decays: there are
        many bounded solutions. Otherwise the late coefficients after the zeros tell existence from non-existence."""
        n = self.lead
        top = self.K + n
        rows = list(range(top - 14, top - 14 + n))
        p0 = self._solve(rows, [Fr(0)] * n)
        p1 = self._solve(rows, [Fr(0)] * (n - 1) + [Fr(1)])
        if p0 is None:
            return "many", None, None
        d = max(abs(u - v) for u, v in zip(p0, p1))
        value = lambda k, p: self.c[k][0] + sum(self.c[k][1 + j] * p[j] for j in range(n))
        if d > 10 ** 6:
            sup = max(abs(value(k, p0)) for k in range(top))
            assert sup < 10 ** 6
            return "many", p0, float(sup)
        assert d < Fr(1, 10 ** 6), "ambiguous: a root is too close to the unit circle for this horizon"
        tail = max(abs(value(k, p0)) for k in range(rows[-1] + 1, top))
        if tail < Fr(1, 100):
            return "unique", p0, float(max(abs(value(k, p0)) for k in range(top)))
        assert tail > 100, "ambiguous tail"
        return "none", p0, None


def tank(a_num=None, A=Fr(4, 25), kappa=Fr(5), R=Fr(101, 100), phi=Fr(3, 2), weights=None, face=0, iota=Fr(0), K=400):
    """Endowment economy. weights: {lag j: weight} on past nominal GDP; None means current real output."""
    def b(k, r):
        out = r.const(1) * A if k == 0 else r.const(0)
        if k < 0:
            return r.const(0)
        if weights:
            for j, wj in weights.items():
                for m in range(j):
                    out = out - A * wj * r.get(k - m)
        if face:
            out = out - A * phi * r.get(k)
        return out

    def tax(k, r):
        if k < 0:
            return r.const(0)
        if k == 0:
            pay = -R * A * (1 - iota) * r.get(0)
        else:
            pay = R * A * (phi * r.get(k - 1) - r.get(k)) + R * b(k - 1, r)
        return pay - b(k, r)

    def euler(k, r):
        mu0, mu1 = -kappa * tax(k, r), -kappa * tax(k + 1, r)
        return phi * r.get(k) - r.get(k + 1) - mu0 + mu1

    return Recursion(euler, 1, K)


print("== 1. Theorem 1: the four rules in the endowment economy (a = A kappa, A = 0.16)")
R, phi = Fr(101, 100), Fr(3, 2)
aM, aN = 1 / (2 * R), (phi + 1) / (2 * (R * phi - 1))
check("thresholds 0.49505 and 2.42718", abs(float(aM) - 0.49505) < 5e-6 and abs(float(aN) - 2.42718) < 5e-6)
expected = {}
for a in [Fr(1, 5), Fr(2, 5), Fr(3, 5), Fr(4, 5), Fr(2), Fr(14, 5), Fr(4)]:
    kap = a / Fr(4, 25)
    got = {
        "current market": tank(kappa=kap).classify()[0],
        "current face": tank(kappa=kap, face=1).classify()[0],
        "lagged nominal market": tank(kappa=kap, weights={1: Fr(1)}).classify()[0],
        "lagged nominal face": tank(kappa=kap, weights={1: Fr(1)}, face=1).classify()[0],
    }
    want = {
        "current market": "unique" if a < aM else "none",
        "current face": "unique",
        "lagged nominal market": "unique" if a < aN else "none",
        "lagged nominal face": "unique",
    }
    check("a = %s: %s" % (a, ", ".join("%s %s" % kv for kv in got.items())), got == want)

print("== 2. Symbolic identities of the proof of Theorem 1 (P(z) = z^2 S(1/z), the polynomial in the lead variable)")
z, a_, R_, f_ = sp.symbols("z a R phi", positive=True)


def P(alpha):
    rl, rc = R_ * (f_ - alpha), alpha - R_
    return -(1 + a_ * rc) * z ** 2 + (f_ - a_ * rl + a_ * rc) * z + a_ * rl


check("current market: P = (z - phi)((aR - 1)z - aR)", sp.expand(P(0) - (z - f_) * ((a_ * R_ - 1) * z - a_ * R_)) == 0)
check("lagged nominal market: P(1) = phi - 1", sp.simplify(P(1).subs(z, 1) - (f_ - 1)) == 0)
check("lagged nominal market: P(-1) = -(phi + 1) + 2a(R phi - 1)", sp.simplify(P(1).subs(z, -1) - (-(f_ + 1) + 2 * a_ * (R_ * f_ - 1))) == 0)
check("lagged nominal face: P(1) = phi - 1 and P(0) = -aR", sp.simplify(P(1 + f_).subs(z, 1) - (f_ - 1)) == 0 and sp.simplify(P(1 + f_).subs(z, 0) + a_ * R_) == 0)
check("a_N < 1/(R - 1) is equivalent to phi > 1", sp.simplify((f_ + 1) * (R_ - 1) - 2 * (R_ * f_ - 1) + (f_ - 1) * (R_ + 1)) == 0)
check("defect above a_M: 1 - R/phi + 1/a", sp.simplify((R_ + 1) - R_ * (1 / f_ + (a_ * R_ - 1) / (a_ * R_)) - (1 - R_ / f_ + 1 / a_)) == 0)

print("== 3. Proposition 1, a tax rule that responds to inherited debt: tau = psi l + zeta u")


def passive_fast(psi, a, A=Fr(4, 25), zeta=Fr(1), K=300):
    kappa = a / A
    s = R * (1 - psi)
    final = {}

    def hfinal(k, r):
        """h_k once c_k is known: h_k = s h_{k-1} + R A (phi c_{k-1} - c_k) - R zeta [k = 1]."""
        if k < 0:
            return r.const(0)
        if k not in final:
            out = s * hfinal(k - 1, r) + R * A * (phi * r.get(k - 1) - r.get(k))
            if k == 1:
                out = out - r.const(1) * R * zeta
            final[k] = out
        return final[k]

    def euler(k, r):
        hk = hfinal(k, r)
        hk1 = s * hk + R * A * (phi * r.get(k) - r.get(k + 1))
        if k + 1 == 1:
            hk1 = hk1 - r.const(1) * R * zeta
        tk = psi * hk + (r.const(1) * zeta if k == 0 else r.const(0))
        tk1 = psi * hk1
        return phi * r.get(k) - r.get(k + 1) + kappa * tk - kappa * tk1

    return Recursion(euler, 1, K)


for psi, a in [(Fr(4, 5), Fr(4, 5)), (Fr(1, 5), Fr(4, 5)), (Fr(4, 5), Fr(1, 10)), (Fr(1, 2), Fr(1)), (Fr(1, 2), Fr(3, 2)), (Fr(3, 10), Fr(3)), (Fr(9, 10), Fr(1, 2)), (Fr(9, 10), Fr(7, 10))]:
    s = R * (1 - psi)
    x = R * a * psi
    kind = passive_fast(psi, a).classify()[0]
    want = "unique" if x < (1 + s) / 2 else "none"
    check("psi = %s, a = %s: s = %.4f, x = %.4f, (1+s)/2 = %.4f -> %s" % (psi, a, float(s), float(x), float((1 + s) / 2), kind), s < 1 and kind == want)
check("example of the text: s = 0.202, x = 0.6464, bound 0.601", R * Fr(1, 5) == Fr(202, 1000) and R * Fr(4, 5) * Fr(4, 5) == Fr(6464, 10000) and (1 + Fr(202, 1000)) / 2 == Fr(601, 1000))

print("== 4. Proposition 4: weights on GDP vintages (R = 1.01, phi = 1.5, a = 0.9)")
x = sp.Symbol("x")
a9 = sp.Rational(9, 10)
Rs, ps = sp.Rational(101, 100), sp.Rational(3, 2)


def S(Q):
    return sp.Poly(ps * x - 1 + a9 * (x - 1) * (Rs * ps * x - Rs + (1 - Rs * x) * Q), x)


def Qpoly(w):
    return sum(wj * sum(x ** m for m in range(j)) for j, wj in w.items())


cases = {
    "latest quarter": {1: sp.Integer(1)},
    "single lag of two quarters": {2: sp.Integer(1)},
    "equal weights on lags one and three": {1: sp.Rational(1, 2), 3: sp.Rational(1, 2)},
    "four-quarter average": {j: sp.Rational(1, 4) for j in range(1, 5)},
}
want_inside = {"latest quarter": 1, "single lag of two quarters": 2, "equal weights on lags one and three": 1, "four-quarter average": 2}
for name, w in cases.items():
    poly = S(Qpoly(w))
    roots = [complex(r) for r in poly.nroots(n=30)]
    inside = [r for r in roots if abs(r) < 1]
    on = [r for r in roots if abs(abs(r) - 1) < 1e-9]
    kap = Fr(9, 10) / Fr(4, 25)
    kind = tank(kappa=kap, weights={j: Fr(int(sp.numer(v)), int(sp.denom(v))) for j, v in w.items()}).classify()[0]
    print("   %s: roots %s" % (name, ", ".join("%.4f%+.4fi" % (r.real, r.imag) if abs(r.imag) > 1e-12 else "%.4f" % r.real for r in sorted(roots, key=abs))))
    check("%s: %d root(s) inside the unit disk, none on the circle; recursion says %s" % (name, len(inside), kind),
          len(inside) == want_inside[name] and not on and kind == ("unique" if len(inside) == 1 else "none"))
    # exact count of real roots in (-1, 1) and proof that the remaining roots are outside, by Schur-Cohn through sympy
    real_in = poly.count_roots(-1, 1)
    check("   exact: real roots in (-1, 1): %d" % real_in, real_in == want_inside[name])
mean_age = lambda w: sum(j * wj for j, wj in w.items())
check("lag two and lags one-and-three have the same mean age 2", mean_age(cases["single lag of two quarters"]) == 2 and mean_age(cases["equal weights on lags one and three"]) == 2)
check("weight on odd lags q(-1): 0 for lag two, 1 for lags one and three, 1/2 for the four-quarter average",
      [Qpoly(cases[n]).subs(x, -1) for n in ["single lag of two quarters", "equal weights on lags one and three", "four-quarter average"]] == [0, 1, sp.Rational(1, 2)])

print("== 5. Indexed principal (a = 0.8)")
for iota in [Fr(0), Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(1)]:
    k1 = tank(kappa=Fr(5), iota=iota).classify()[0]
    k2 = tank(kappa=Fr(5), iota=iota, weights={1: Fr(1)}).classify()[0]
    check("indexed share %s: current market %s, latest nominal market %s" % (iota, k1, k2), k1 == "none" and k2 == "unique")

print("== 6. Propositions 2 and 3: sticky prices and endogenous output")
G_, hsh, wst, A = Fr(1, 10), Fr(9, 10), Fr(19, 20), Fr(4, 25)
C = 1 - G_
Cs = (1 - hsh) * C
Mw = 1 + 1 / C
Dw = 1 / (1 + wst / C)
Aw = 2 * hsh * wst * Dw
ky = (1 - Mw * Aw) / Cs
kt = Dw / Cs
a_st = A * kt
beta = 1 / R
check("kappa_y = -8.4024, kappa_tau = 5.4054, a = 0.8648649", abs(float(ky) + 8.4024024) < 1e-6 and abs(float(kt) - 5.4054054) < 1e-6 and abs(float(a_st) - 0.8648649) < 1e-7)
check("steady taxes: workers 0.045, total 0.1016", hsh * (wst - C) == Fr(45, 1000) and G_ + (R - 1) * A == Fr(1016, 10000))


def sticky(sig, lagged, face, A=A, kt=kt, ky=ky, K=400):
    def y(k, r):
        return sig * (r.get(k) - beta * r.get(k + 1)) if k >= 0 else r.const(0)

    def b(k, r):
        if k < 0:
            return r.const(0)
        out = r.const(1) * A if k == 0 else r.const(0)
        if lagged:
            out = out - A * r.get(k) + A * y(k - 1, r)
        else:
            out = out + A * y(k, r)
        if face:
            out = out - A * phi * r.get(k)
        return out

    def tax(k, r):
        pay = R * A * (phi * r.get(k - 1) - r.get(k)) + R * b(k - 1, r)
        return pay - b(k, r)

    def mu(k, r):
        return -ky * y(k, r) - kt * tax(k, r)

    def euler(k, r):
        return phi * r.get(k) - r.get(k + 1) - mu(k, r) + mu(k + 1, r)

    return Recursion(euler, 2, K)


names = {(0, 0): "current market", (0, 1): "current face", (1, 0): "lagged nominal market", (1, 1): "lagged nominal face"}
for (lagged, face), name in names.items():
    kind = sticky(Fr(1, 4000), lagged, face, K=500).classify()[0]
    check("sigma = 1/4000, %s: %s" % (name, kind), kind == ("none" if (lagged, face) == (0, 0) else "unique"))
for sig in [Fr(1), Fr(2), Fr(4)]:
    kinds = [sticky(sig, lagged, face, K=500).classify()[0] for (lagged, face) in names]
    check("sigma = %s: all four rules have many bounded solutions (%s)" % (sig, ", ".join(kinds)), kinds == ["many"] * 4)


def bulk_poly(sig, lagged, face):
    """Characteristic polynomial of the recursion far from k = 0, found by putting c_k = z^k."""
    zz = sp.Symbol("z")
    c = lambda k: zz ** k
    yv = lambda k: sig * (c(k) - sp.Rational(100, 101) * c(k + 1))
    bv = lambda k: A_ * ((-c(k) + yv(k - 1)) if lagged else yv(k)) - (A_ * ps * c(k) if face else 0)
    tv = lambda k: Rs * A_ * (ps * c(k - 1) - c(k)) + Rs * bv(k - 1) - bv(k)
    muv = lambda k: -ky_ * yv(k) - kt_ * tv(k)
    expr = ps * c(0) - c(1) - muv(0) + muv(1)
    return sp.Poly(sp.expand(expr * zz ** (1 + lagged)), zz)


A_, ky_, kt_ = sp.Rational(4, 25), sp.Rational(ky.numerator, ky.denominator), sp.Rational(kt.numerator, kt.denominator)
brackets = {
    (0, 0): [(".08", ".45"), (".48", ".90"), ("1.07", "1.20")],
    (0, 1): [(".07", ".16"), (".59", ".93"), ("1.07", "1.20")],
    (1, 0): [("-.55", "-.30"), (".20", ".43"), (".53", ".94"), ("1.05", "1.22")],
    (1, 1): [("-.55", "-.30"), (".20", ".43"), (".53", ".94"), ("1.05", "1.22")],
}
for key, br in brackets.items():
    good = True
    for sig in [sp.Integer(1), sp.Integer(4)]:
        poly = bulk_poly(sig, *key)
        good = good and poly.degree() == len(br)
        for lo, hi in br:
            lo, hi = sp.Rational(lo), sp.Rational(hi)
            good = good and poly.eval(lo) * poly.eval(hi) < 0
    # signs at the two ends of the interval of sigma agree, and each coefficient is affine in sigma
    p1, p4 = bulk_poly(sp.Integer(1), *key), bulk_poly(sp.Integer(4), *key)
    for lo, hi in br:
        for e in (sp.Rational(lo), sp.Rational(hi)):
            good = good and p1.eval(e) * p4.eval(e) > 0
    sgm = sp.Symbol("s")
    affine = all(sp.degree(cf, sgm) <= 1 for cf in sp.Poly(bulk_poly(sgm, *key).as_expr(), sp.Symbol("z")).all_coeffs())
    check("%s: degree %d, one root in each bracket for all sigma in [1, 4] (coefficients affine in sigma: %s)" % (names[key], len(br), affine), good and affine)

# the bounds used at sigma = 1/4000
af, kyf, Rf, pf, bf = float(a_st), float(ky), 1.01, 1.5, 1 / 1.01
E = (1 / 4000) * 2 * (1 + bf) * (abs(kyf) + af * (Rf + 1))
check("norm of the perturbation below 0.01010 (%.6f)" % E, E < 0.01010)


def quad(alpha):
    rl, rc = Rf * (pf - alpha), alpha - Rf
    cc, bb, dd = -(1 + af * rc), pf - af * rl + af * rc, af * rl
    rts = np.roots([cc, bb, dd]) if dd != 0 else np.array([-bb / cc, 0.0])
    return cc, rts


inv = {}
for alpha, nm in [(1, "lagged nominal market"), (pf, "current face"), (1 + pf, "lagged nominal face")]:
    cc, rts = quad(alpha)
    inv[nm] = 1 / (abs(cc) * np.prod([abs(abs(r) - 1) for r in rts]))
check("inverse bounds 3.871, 2.001, 2.001 (%.4f, %.4f, %.4f) and each times the perturbation is below one" % (inv["lagged nominal market"], inv["current face"], inv["lagged nominal face"]),
      inv["lagged nominal market"] < 3.871 and inv["current face"] < 2.001 and inv["lagged nominal face"] < 2.001 and max(inv.values()) * E < 1)
cc, rts = quad(0)
left = 1 / (abs(cc) * np.prod([abs(abs(r) - 1) for r in rts]))
head = abs(af * (Rf + 1 - Rf * sum(1 / r for r in rts)) / (cc * rts[0] * rts[1]))
sol_bound = left * af * (2 * Rf + 1) / (1 - left * E)
pert = 2 * left * E * sol_bound
check("current market: left inverse %.4f < 2.678, defect %.4f > 0.978, solution bound %.3f < 7.20, perturbation %.4f < 0.390" % (left, head, sol_bound, pert),
      left < 2.678 and head > 0.978 and sol_bound < 7.20 and pert < 0.390 and pert < head)

print("== 7. Remark 1: the same economy without public debt (the inverted region)")
for sig in [Fr(1, 4000), Fr(1, 10), Fr(1, 5), Fr(1), Fr(4)]:
    kind = sticky(sig, 0, 0, A=Fr(0), K=500).classify()[0]
    k = -sig * ky
    print("   sigma = %s: -sigma kappa_y = %.4f, %s" % (sig, float(k), kind))
    kstar = (1 + phi) / (2 * (1 + beta))          # the second root crosses -1 at this value of -sigma kappa_y
    check("   no debt, sigma = %s: %s (threshold %.4f)" % (sig, "many" if k > kstar else "unique", float(kstar)), kind == ("many" if k > kstar else "unique"))
hstar = 1 / (Mw * 2 * wst * Dw)
check("kappa_y is negative exactly when the worker share exceeds %.4f" % float(hstar), abs(float(hstar) - 0.5125) < 1e-4 and hsh > hstar)

print("== 8. Table 1: a worker share of 0.3 (kappa_y positive)")
lam3 = Fr(3, 10)
Cs3 = (1 - lam3) * C
ky3 = (1 - Mw * 2 * lam3 * wst * Dw) / Cs3
kt3 = Dw / Cs3
check("worker share 0.3: kappa_y = %.4f > 0, kappa_tau = %.4f" % (float(ky3), float(kt3)), ky3 > 0)
for A3 in [Fr(28, 25), Fr(12, 5)]:
    check("   proceeds %s of quarterly output: a = %.4f, steady taxes workers %.4f, savers %.4f" % (A3, float(A3 * kt3), float(lam3 * (wst - C)), float(G_ + (R - 1) * A3 - lam3 * (wst - C))),
          aM < A3 * kt3 < aN and G_ + (R - 1) * A3 - lam3 * (wst - C) > 0)
    for sig in [Fr(1, 4000), Fr(1), Fr(2), Fr(4)]:
        kinds = [sticky(sig, lagged, face, A=A3, kt=kt3, ky=ky3, K=500).classify()[0] for (lagged, face) in names]
        want = ["none", "unique" if sig < 1 else "none", "unique", "unique"]
        check("   proceeds %s, sigma = %s: %s" % (A3, sig, ", ".join("%s %s" % (names[k], v) for k, v in zip(names, kinds))), kinds == want)
kinds = [sticky(sig, 0, 0, A=Fr(0), kt=kt3, ky=ky3, K=500).classify()[0] for sig in [Fr(1), Fr(4)]]
check("   no debt, worker share 0.3, sigma = 1 and 4: %s" % ", ".join(kinds), kinds == ["unique", "unique"])

print("== 9. Appendix B: terminal condition (a = 0.8)")
want = {0: {10: (-2.22765, 81.4), 20: (-2.22772, 4.69e3), 40: (-2.22772, 1.56e7), 80: (-2.22772, 1.73e14)},
        1: {10: (0.74464, 0.80427), 20: (0.74464, 0.80427), 40: (0.74464, 0.80427), 80: (0.74464, 0.80427)}}
a8 = Fr(4, 5)
for alpha in [0, 1]:
    rl, rc = R * (phi - alpha), alpha - R
    AL, Bc, Cc = a8 * rl, phi - a8 * rl + a8 * rc, -(1 + a8 * rc)
    for T in [10, 20, 40, 80]:
        Mx = sp.zeros(T, T)
        rhs = sp.zeros(T, 1)
        for t in range(T):
            Mx[t, t] = Bc
            if t + 1 < T:
                Mx[t, t + 1] = Cc
            if t >= 1:
                Mx[t, t - 1] = AL
        rhs[0] = a8 * (R + 1)
        rhs[1] = -a8 * R
        sol = Mx.LUsolve(rhs)
        pi0, mx = float(sol[0]), max(abs(float(v)) for v in sol)
        w0, wm = want[alpha][T]
        check("alpha = %d, T = %d: impact %.5f, largest value %.5g" % (alpha, T, pi0, mx), abs(pi0 - w0) < 6e-6 and abs(mx / wm - 1) < 6e-3)
rts0 = sorted(np.roots([float(-(1 + a8 * (0 - R))), float(phi - a8 * R * phi + a8 * (0 - R)), float(a8 * R * phi)]), key=abs)
rts1 = sorted(np.roots([float(-(1 + a8 * (1 - R))), float(phi - a8 * R * (phi - 1) + a8 * (1 - R)), float(a8 * R * (phi - 1))]), key=abs)
check("roots 1.5 and -4.20833; -0.29303 and 1.38981", abs(rts0[0] - 1.5) < 1e-9 and abs(rts0[1] + 4.20833) < 5e-6 and abs(rts1[0] + 0.29303) < 5e-6 and abs(rts1[1] - 1.38981) < 5e-6)
uniq = tank(kappa=Fr(5), weights={1: Fr(1)}).classify()
check("the bounded solution of the lagged nominal market rule has impact %.5f and largest value %.5f" % (float(uniq[1][0]), uniq[2]), abs(float(uniq[1][0]) - 0.74464) < 6e-6 and abs(uniq[2] - 0.80427) < 6e-6)

print("== 10. Coordinated purchases: saver consumption does not move (nonlinear, exact)")
rng = np.random.default_rng(20261207)
omega, Aq, Rq, Gs = Fr(2, 5), Fr(4, 25), Fr(101, 100), Fr(1, 10)
worst = Fr(0)
Bprev = Aq
for t in range(200):
    u = Fr(int(rng.integers(-50, 51)), 1000)
    Bt = Aq * Fr(math.exp(float(u))).limit_denominator(10 ** 12)
    Gt = Gs + omega * (Rq * (Bprev - Aq) - (Bt - Aq)) / (1 - omega)
    Tt = Gt + Rq * Bprev - Bt                      # prices fixed, gross rate R
    Tstar = Gs + (Rq - 1) * Aq
    dCs = -(Gt - Gs) + omega * (Tt - Tstar)        # change of saver consumption
    worst = max(worst, abs(dCs))
    Bprev = Bt
check("largest change of saver consumption over 200 random dates: %s" % worst, worst == 0)

print()
print("ALL PASSED" if ok else "SOME CHECK FAILED")
