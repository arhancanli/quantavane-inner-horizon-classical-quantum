"""Quantum energy flux at the inner horizon of a Reissner-Nordstroem-de Sitter black hole close to maximal charge.
Floating-point illustration (no error bounds) of Theorem 2, Corollary 3 and Table 1 of paper/main.tex. No theorem uses this program.

Method 1: the scattering formula (8) for n_l.  Runge-Kutta (DOP853) in the tortoise coordinate, starting next to each horizon.
Method 2: the identity (10) for n_l.  Power series in r, also along half circles in the complex r-plane around the two inner horizons.
Units M = 1, hbar = c = G = 1.  Needs numpy, scipy, mpmath.   Usage: python3 checks.py
"""
import sys, time
import numpy as np, mpmath as mp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import rgamma
mp.mp.dps = 50
LMAX = 2

class Hole:
    """r_o < 0 < r_- < r_+ < r_c for given Lam (M = 1) and Q^2 = Q_e^2 (1 - eta), or Q^2 given directly"""
    def __init__(s, Lam, eta=None, Q2=None):
        L = mp.mpf(repr(Lam))
        y = mp.findroot(lambda y: y*(1-2*y/3)**2-L, (mp.mpf('0'), mp.mpf('0.5')), solver='anderson')
        r0 = mp.sqrt(y/L); s.r0 = float(r0); s.Qe2 = float(r0**2-L*r0**4); s.h = float(1-2*y)
        q2 = (r0**2-L*r0**4)*(1-mp.mpf(repr(eta))) if Q2 is None else mp.mpf(repr(Q2))
        s.Q = float(mp.sqrt(q2)); s.dQ2 = float(r0**2-L*r0**4-q2)
        R = sorted([mp.re(z) for z in mp.polyroots([-L/3, 0, 1, -2, q2], maxsteps=400, extraprec=400)])
        ro, rm, rp, rc = R
        s.Lam = Lam; s.ro, s.rm, s.rp, s.rc = [float(z) for z in R]; s.eps = float(rp-rm)
        F1 = lambda r: 2*r-2-4*L*r**3/3
        s.km, s.kp, s.kc = [float(abs(F1(r))/(2*r*r)) for r in (rm, rp, rc)]
        s.root = {'o': s.ro, '-': s.rm, '+': s.rp, 'c': s.rc}
        s.diff = {(a, b): float(x-z) for a, x in zip('o-+c', R) for b, z in zip('o-+c', R)}     # exact differences of roots

def fW(H, base, x, l, m):
    """f, V at r = base + x; differences to the roots without cancellation"""
    r = H.root[base]+x; d = [x+H.diff[base, b] for b in 'o-+c']; c = -H.Lam/(3*r*r)
    p = d[0]*d[1]*d[2]*d[3]; f = c*p
    dp = d[1]*d[2]*d[3]+d[0]*d[2]*d[3]+d[0]*d[1]*d[3]+d[0]*d[1]*d[2]
    f1 = c*dp-2*f/r
    return f, f*(l*(l+1)/r**2+f1/r+m)

# ---------------------------------------------------------------- method 1
def wave(H, base, side, x1, w, l, m):
    """u = e^{-i w s} g, s -> -infinity at the horizon 'base'; from |x| = small to x1 on the given side. Returns u, u_s at x1."""
    k = {'-': H.km, '+': H.kp, 'c': H.kc}[base]
    gap = min(abs(H.diff[base, b]) for b in 'o-+c' if b != base); d0 = 1e-7*gap
    V0 = fW(H, base, side*d0, l, m)[1]; s0 = np.log(d0)/(2*k); n = len(w)
    c = V0/(4*k*(k-1j*w)); y0 = np.concatenate([[np.log(d0)+0j], 1+c, 2*k*c])
    def rhs(s, y):
        d = np.exp(y[0].real); f, V = fW(H, base, side*d, l, m); g, p = y[1:n+1], y[n+1:]
        return np.concatenate([[abs(f)/d], p, 2j*w*p+V*g])
    ev = lambda s, y: y[0].real-np.log(abs(x1)); ev.terminal = True
    S = solve_ivp(rhs, (s0, s0+1e7), y0, method='DOP853', rtol=3e-13, atol=1e-15, events=ev, max_step=20/max(abs(w).max(), k))
    s1, y = S.t[-1], S.y[:, -1]; e = np.exp(-1j*w*s1); g, p = y[1:n+1], y[n+1:]
    return e*g, e*(p-1j*w*g)

def coeff1(H, w, l, m):
    R0 = min(0.3*H.rp, 0.4*(H.rc-H.rp))
    a, a_ = wave(H, '+', +1, R0, w, l, m)                                   # u_+^-
    c, c_ = wave(H, 'c', -1, H.rc-H.rp-R0, w, l, m); c_ = -c_               # u_c^+
    W = a*c_-a_*c; W2 = np.conj(a)*c_-np.conj(a_)*c
    T = 2j*w/W; R = -W2/W
    h = H.eps/2
    b, b_ = wave(H, '+', -1, h, w, l, m)                                    # u_+^- inside
    d, d_ = wave(H, '-', +1, H.eps-h, w, l, m); d_ = -d_                    # u_-^+
    R2 = (np.conj(d)*b_-np.conj(d_)*b)/(2j*w); T2 = -(d*b_-d_*b)/(2j*w)
    return T, R, T2, R2

def coth(x): return 1/np.tanh(x)
def bose(w, k): return 1/np.expm1(2*np.pi*w/k)

def n1(H, w, l, m, sign=+1):
    T, R, T2, R2 = coeff1(H, w, l, m)
    tau, A, B = abs(T)**2, abs(T2)**2, abs(R2)**2
    n = tau*A*coth(np.pi*w/H.kc)+(abs(R)**2*A+B)*coth(np.pi*w/H.kp)+sign*2*np.real(R*T2*R2)/np.sinh(np.pi*w/H.kp)-coth(np.pi*w/H.km)
    return n, tau, max(np.max(abs(tau+abs(R)**2-1)), np.max(abs(A-B-1)))

# ---------------------------------------------------------------- method 2
def polys(H, X, w, l, m, h):
    """Taylor coefficients (in t, r = r_+ + X + h t) of F^2, F F', w^2 r^4 - F (L + m r^2)"""
    F = np.array([-H.Lam/3+0j])
    for b in 'o-+c': F = np.convolve(F, [X+H.diff['+', b], h])
    r = np.array([H.rp+X, h]); r2 = np.convolve(r, r); r4 = np.convolve(r2, r2)
    G = np.zeros(7, complex); G[:5] += l*(l+1)*F; G += m*np.convolve(F, r2)
    dF = F[1:]*np.arange(1, 5)
    return F, np.convolve(F, F), np.convolve(F, dF), r4*h*h, G*h*h

def step(H, X, h, y, w, l, m, N=46):
    """one Taylor step from r_+ + X to r_+ + X + h for y = (chi, F dchi/dr)"""
    F, p2, p1, r4, G = polys(H, X, w, l, m, h)
    p0 = -np.repeat(G[:, None], len(w), 1); p0[:5] += r4[:, None]*w**2
    a = np.zeros((N+2, len(w)), complex); a[0] = y[0]; a[1] = y[1]*h/F[0]
    for n in range(N):
        q = np.zeros(len(w), complex)
        for k in range(1, min(8, n+1)+1): q += p2[k]*(n-k+2)*(n-k+1)*a[n-k+2]
        for k in range(0, min(7, n)+1): q += p1[k]*(n-k+1)*a[n-k+1]
        for k in range(0, min(6, n)+1): q += p0[k]*a[n-k]
        a[n+2] = -q/(p2[0]*(n+2)*(n+1))
    return a.sum(0), (np.arange(N+2)[:, None]*a).sum(0)*F.sum()/h

def go(H, X, X1, y, w, l, m):
    """along the straight segment from X to X1"""
    X, X1 = complex(X), complex(X1)
    while X != X1:
        d = [X+H.diff['+', b] for b in 'o-+c']; F = abs(H.Lam/3*d[0]*d[1]*d[2]*d[3])
        lim = min(0.3*min(abs(z) for z in d), 2.0*F/(abs(H.rp+X)**2*abs(w).max()))
        h = X1-X
        if abs(h) > lim: h *= lim/abs(h)
        y = step(H, X, h, y, w, l, m); X = X1 if h == X1-X else X+h
    return y

def frob(H, base, side, w, l, m, N=60):
    """chi = |x|^(-i w/2k) (1 + a_1 x + ...)/r_i at the horizon 'base'; returns offset from r_+ and y = (chi, F chi')"""
    k = {'-': H.km, '+': H.kp, 'c': H.kc}[base]
    gap = min(abs(H.diff[base, b]) for b in 'o-+c' if b != base); h = side*gap*min(0.25, 1.2*k/abs(w).max())
    X0 = H.diff[base, '+']; F = np.array([-H.Lam/3+0j])
    for b in 'o-+c': F = np.convolve(F, [H.diff[base, b], h])
    F[0] = 0; q = F[1:]                                                    # F = t q(t)
    r = np.array([H.root[base], h]); r2 = np.convolve(r, r); r4 = np.convolve(r2, r2)*h*h
    p2 = np.convolve(q, q); p1 = np.convolve(q, F[1:]*np.arange(1, 5))
    G = np.zeros(7, complex); G[:5] += l*(l+1)*F; G += m*np.convolve(F, r2); G *= h*h
    p0 = -np.repeat(G[:, None], len(w), 1); p0[:5] += r4[:, None]*w**2
    sg = -1j*w/(2*k); a = np.zeros((N, len(w)), complex); a[0] = 1/H.root[base]
    ind = lambda z: p2[0]*z*(z-1)+p1[0]*z+p0[0]
    for n in range(1, N):
        z = np.zeros(len(w), complex)
        for j in range(1, n+1):
            e = sg+n-j; c = 0
            if j < len(p2): c = c+p2[j]*e*(e-1)
            if j < len(p1): c = c+p1[j]*e
            if j < len(p0): c = c+p0[j]
            z = z+c*a[n-j]
        a[n] = -z/ind(sg+n)
    ph = np.exp(sg*np.log(abs(h))); chi = a.sum(0)*ph
    return X0+h, np.array([chi, ((sg+np.arange(N)[:, None])*a).sum(0)*ph*F.sum()/h])

def wr(a, b): return a[0]*b[1]-a[1]*b[0]

def n2(H, w, l, m):
    Xc, yc = frob(H, 'c', -1, w, l, m)                                      # u_c^+ : e^{-i w s'} with s' = -s
    R0 = min(0.3*H.rp, 0.4*(H.rc-H.rp)); y2 = go(H, Xc, R0, yc, w, l, m)
    Xp, yp = frob(H, '+', +1, w, l, m); e = go(H, Xp, R0, yp, w, l, m)      # u_+^-
    tau = abs(2*w/wr(e, y2))**2
    Xi, yi = frob(H, '+', -1, w, l, m); Xm, ym = frob(H, '-', +1, w, l, m)
    a = go(H, Xi, -H.eps/2, yi, w, l, m); b = go(H, Xm, -H.eps/2, ym, w, l, m)   # u_+^-, u_-^+
    B = abs(wr(np.conj(b), a)/(2*w))**2
    J = np.zeros(len(w)); ok = w < 9*H.km
    if ok.any():
        cen, z = -H.eps/2, R0+H.eps/2; j = []
        for up in (+1, -1):
            y = np.array([y2[0][ok], y2[1][ok]]); P = [cen+z*np.exp(1j*up*np.pi*k/12) for k in range(13)]
            for k in range(12): y = go(H, P[k], P[k+1], y, w[ok], l, m)
            j.append(np.imag(np.conj(y[0])*y[1]))
        J[ok] = (j[0]-j[1])/w[ok]/(4*np.sinh(np.pi*w[ok]/H.kp)*np.sinh(np.pi*w[ok]/H.km))
    Nc, Np, Nm = bose(w, H.kc), bose(w, H.kp), bose(w, H.km)
    return 2*tau*Nc+tau*(B*(1+2*Nc)-Np-Nm+J), tau

# ---------------------------------------------------------------- sums
def panels(H):
    k = H.km; e = [0, .5*k, 1.5*k, 4*k, 9*k]; top = 7*H.kc
    while e[-1]*2.2 < top: e.append(e[-1]*2.2)
    e.append(max(top, 1.5*e[-1])); return e
GX, GW = np.polynomial.legendre.leggauss(12)

def flux(H, m, method, lmax=LMAX, sign=+1):
    """K, net power/area, power absorbed/area (all as 1/(16 pi^2 r_-^2) sum (2l+1) int w ...), largest violation of unitarity"""
    tot = net = gross = 0; bad = 0; e = panels(H)
    for a, b in zip(e[:-1], e[1:]):
        w = (a+b)/2+(b-a)/2*GX; q = GW*(b-a)/2*w
        for l in range(lmax+1):
            if method == 1:
                n, tau, u = n1(H, w, l, m, sign); bad = max(bad, u)
            else: n, tau = n2(H, w, l, m)
            tot += (2*l+1)*np.dot(q, n); g = 2*(2*l+1)*np.dot(q, tau*bose(w, H.kc)); gross += g
            net += g-2*(2*l+1)*np.dot(q, tau*bose(w, H.kp))
    c = 1/(16*np.pi**2*H.rm**2)
    return c*tot, c*net, c*gross, bad

def K_ext(Lam, m, lmax=1):
    """exactly extremal hole: u = e^{-i w s} g(X), start with the formal series of g at X = 0"""
    H = Hole(Lam, 1e-3); r0 = H.r0; y = Lam*r0*r0
    rc = -r0+np.sqrt(3/Lam-2*r0**2); ro = -2*r0-rc; kc = Lam*(rc-ro)*(rc-r0)**2/(6*rc**2); k0 = kc
    def fw(X, l):
        r = r0+X; c = Lam/3*(r-ro)*(rc-r)/r**2; f = X*X*c
        f1 = 2*X*c+X*X*Lam/3*((rc-r)-(r-ro))/r**2-2*f/r
        return f, f*(l*(l+1)/r**2+f1/r+m)
    tot = 0; e = [0, .02*kc, .1*kc, .4*kc, 1.2*kc, 3*kc, 7*kc]; X1 = min(0.3*r0, 0.4*(rc-r0))
    for a, b in zip(e[:-1], e[1:]):
        for x, gw in zip(GX, GW):
            w = (a+b)/2+(b-a)/2*x
            for l in range(lmax+1):
                a0 = Lam/3*(r0-ro)*(rc-r0)/r0**2; X0 = min(1e-3*w, 1e-3)
                W0 = l*(l+1)/r0**2+m; h1 = -2*l*(l+1)/r0**3+2*a0/r0                     # W = W0 + h1 X + O(X^2)
                g1 = W0/(-2j*w); g2 = (2*a0*g1*1-W0*g1-h1)/(4j*w)                      # (f g')' - 2 i w g' - W g = 0
                f0 = fw(X0, l)[0]; y0 = [np.log(X0)+0j, 1+g1*X0+g2*X0**2, f0*(g1+2*g2*X0)]
                def rhs(t, z):                                                             # t = ln X
                    X = np.exp(t); f, V = fw(X, l); q = X/f
                    return [1+0j, z[2]*q, (2j*w*z[2]+V*z[1])*q]
                S = solve_ivp(rhs, (np.log(X0), np.log(X1)), y0, method='DOP853', rtol=1e-11, atol=1e-14)
                u, us = S.y[1, -1], S.y[2, -1]-1j*w*S.y[1, -1]
                d0 = 1e-7*(rc-r0); f, V = fw(rc-r0-d0, l); c = V/(4*k0*(k0-1j*w))
                def rh2(t, z):
                    d = np.exp(t); f, V = fw(rc-r0-d, l); q = d/f
                    return [z[1]*q, (2j*w*z[1]+V*z[0])*q]
                S = solve_ivp(rh2, (np.log(d0), np.log(rc-r0-X1)), [1+c, 2*k0*c], method='DOP853', rtol=1e-11, atol=1e-14)
                v, vs = S.y[0, -1], -(S.y[1, -1]-1j*w*S.y[0, -1])
                tau = abs(2*w/(u*vs-us*v))**2
                tot += (2*l+1)*gw*(b-a)/2*w*2*tau*bose(w, kc)
    return tot/(16*np.pi**2*r0**2)

def gap(H, m):
    """slowest purely damped mode with l = 0: frequency -i g, wave smooth at r_+ and r_c. Returns g/kappa_- (0 for m = 0 is not counted)"""
    R0 = min(0.3*H.rp, 0.4*(H.rc-H.rp))
    def W(z):
        w = np.array([-1j*z*H.km]); X, y = frob(H, '+', +1, w, 0, m); a = go(H, X, R0, y, w, 0, m)
        X, y = frob(H, 'c', -1, w, 0, m); b = go(H, X, R0, y, w, 0, m)
        return float(np.real(wr(a, b))[0]*rgamma(1-z*H.km/H.kp))
    z = np.linspace(.30, 1.45, 24); v = [W(x) for x in z]
    for i in range(23):
        if v[i]*v[i+1] < 0: return brentq(W, z[i], z[i+1], xtol=1e-9)
    return float('nan')

def main():
    t0 = time.time(); fails = 0
    def check(name, ok):
        nonlocal fails
        fails += (not ok); print(('ok      ' if ok else 'FAILED  ')+name, flush=True)
    print('Published values (S. Hollands, C. Klein, J. Zahn, arXiv:2006.10991, figures; quantavane-quantum-cauchy-horizon, Table 1): Lam M^2 = 0.14, |Q| = M')
    H = Hole(0.14, Q2=1.0)
    for m, val in ((0.0, -1.832e-5), (2*0.14/3, -2.512e-6)):
        a = flux(H, m, 1)[0]; b = flux(H, m, 2)[0]; print('  m = %.4f   K = %.5e (method 1)  %.5e (method 2)   table %.3e' % (m, a, b, val))
        check('table value reproduced', abs(a/val-1) < 1e-3 and abs(b/val-1) < 1e-3)
    Lam = 0.10
    for m in (0.0, 2*Lam/3):
        Kx = K_ext(Lam, m); print('\nLam M^2 = %.2f, mass term m = %.4f: K_ext = %.5e (exactly extremal hole)' % (Lam, m, Kx)); rows = []
        for eta in (1e-2, 1e-3, 1e-4):
            H = Hole(Lam, eta); a, net, gross, bad = flux(H, m, 1); b, net2, gr2, _ = flux(H, m, 2)
            N = 16*np.pi**2*H.rm**2/H.eps**3; r = (a-net)*N; g = (a-gross)*N
            lim = H.dQ2*a/H.km**2*H.h/H.r0**4
            rows.append((H.eps/H.r0, a, b, net, gross, r, g, lim, bad, H.rm/H.r0, gap(H, m)))
            print('  1-Q^2/Q_e^2 = %.0e  eps/r0 = %.5f  K = %.6e (1) %.6e (2)  net power/area %.6e  absorbed/area %.6e  (K-net)/eps^3 %9.2e  (K-absorbed)/eps^3 %9.2e  unitarity %.0e'
                  % ((eta,)+rows[-1][:7]+(bad,)))
        check('two methods agree to 1e-4', all(abs(x[1]/x[2]-1) < 1e-4 for x in rows))
        rr = [abs(x[5]) for x in rows]; gg = [abs(x[6]) for x in rows]
        check('(K-net)/eps^3 stays bounded', rr[2] < 2*max(rr[0], rr[1]))
        # at fixed Lam, M the sums depend on eps through eps^2 up to O(eps^3), and r_- = r_0 - eps/2 + O(eps^2): use (r_-/r_0)^2 K
        e2 = [x[0]**2 for x in rows]; k = [x[1]*x[9]**2 for x in rows]; ex = (k[2]*e2[1]-k[1]*e2[2])/(e2[1]-e2[2])
        print('  value at eps = 0 from the two larger charges: %.5e   K_ext = %.5e' % (ex, Kx))
        print('  (Q_e^2-Q^2) C (1-2 Lam r0^2)/r0^4: %s  ->  K_ext' % ' '.join('%.4e' % x[7] for x in rows))
        check('limit agrees with K_ext to 0.3 percent', abs(ex/Kx-1) < 3e-3)
        lam = (1+np.sqrt(1+4*m*H.r0**2/H.h))/2
        print('  same field, classical: slowest l = 0 mode, decay rate/kappa_- = %s ; limit %.5f' % (' '.join('%.5f' % x[10] for x in rows), lam))
        check('decay rate tends to its limit', abs(rows[2][10]/lam-1) < 0.04 and abs(rows[2][10]/lam-1) < abs(rows[1][10]/lam-1))
        if m > 0: check('at the largest charge the classical field decays faster than kappa_- and K > 0', rows[2][10] > 1 and rows[2][1] > 0)
        if m == 0: check('control: with the absorbed instead of the net power the quotient grows', gg[2] > 5*gg[0] and gg[2] > 5*rr[2])
    H = Hole(Lam, 1e-2); a = flux(H, 0.0, 1)[0]; s = flux(H, 0.0, 1, sign=-1)[0]; b = flux(H, 0.0, 2)[0]
    check('control: wrong sign of the interference term is detected', abs(s/b-1) > 1e-2 and abs(a/b-1) < 1e-4)
    print('time %.0f s' % (time.time()-t0)); print('RESULT ALL CHECKS PASSED' if fails == 0 else 'RESULT FAILED %d' % fails); return fails
if __name__ == '__main__': sys.exit(1 if main() else 0)
