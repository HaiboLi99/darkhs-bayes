"""Continuous Fredholm problem: orthonormal piecewise-constant Galerkin data.
X=L2(1,5), Y=L2(0,5), k(t,s)=|sin(st+1)|/s.
Coordinates use phi_i=1_{I_i}/sqrt(ds), e_j=1_{J_j}/sqrt(dt).
White noise is sampled in e_j coordinates (not pointwise at t_j).
"""

import numpy as np
from numpy.polynomial.legendre import leggauss


"""Fredholm kernel, with NumPy broadcasting."""
def kernel(t, s):
    return np.abs(np.sin(t*s+1.0))/s


"""Reference function used in all three test scripts."""
def truth(s):
    return np.exp(-4*(s-3)**2) + 0.4*np.exp(-12*(s-4)**2)


"""Primitive of |sin(z)| for z>=0 (all arguments here are positive)."""
def _prim(z):
    q = np.floor(z/np.pi)
    r = z - np.pi*q
    return 2*q + 1 - np.cos(r)


"""H[j,q]=integral_{J_j} k(t,s[q]) dt, analytically in t."""
def _tint(t_edges, s):
    s = np.asarray(s, dtype=float).reshape(-1)
    hi = _prim(t_edges[1:, None]*s[None, :] + 1)
    lo = _prim(t_edges[:-1, None]*s[None, :] + 1)
    return (hi-lo)/(s[None, :]**2)


"""Composite Gauss nodes and weights, shape (n, order)."""
def _quad(a, b, n, order):
    z, w = leggauss(order)
    d = (b-a)/n
    left = a + np.arange(n)*d
    x = left[:, None] + (d/2)*(z[None, :]+1)
    wt = np.broadcast_to((d/2)*w[None, :], x.shape)
    return x, wt


"""Galerkin A_ji=<T phi_i,e_j> with analytic t integration.
    Only the s integral is approximated by Gauss quadrature.
"""
def mat(n, m, order=16, block=32):
    if n < 1 or m < 1 or order < 1:
        raise ValueError('n, m and order must be positive')
    ds, dt = 4/n, 5/m
    edges = np.linspace(0, 5, m+1)
    x, w = _quad(1, 5, n, order)
    A = np.empty((m, n))
    for i in range(0, n, block):
        j = min(n, i+block)
        H = _tint(edges, x[i:j].ravel()).reshape(m, j-i, order)
        A[:, i:j] = np.einsum('mio,io->mi', H, w[i:j]) / np.sqrt(ds*dt)
    # F(st+1) is C^1, but has higher-derivative kinks where st+1=k*pi.
    # Split only the affected parameter cells at those points. This is
    # essential when small singular values must be resolved accurately.
    z, wz = leggauss(order)
    for j in range(m):
        cuts = {}
        ta, tb = edges[j], edges[j+1]
        for t in (ta, tb):
            if t <= 0:
                continue
            k0 = int(np.floor((t+1)/np.pi))+1
            k1 = int(np.ceil((5*t+1)/np.pi))-1
            for k in range(max(1,k0), k1+1):
                sc = (k*np.pi-1)/t
                i = int((sc-1)/ds)
                if 0 <= i < n and 1+i*ds+1e-12 < sc < 1+(i+1)*ds-1e-12:
                    cuts.setdefault(i, []).append(sc)
        for i, v in cuts.items():
            knots = [1+i*ds] + sorted(set(v)) + [1+(i+1)*ds]
            val = 0.0
            for a, b in zip(knots[:-1], knots[1:]):
                ss = (a+b)/2 + (b-a)/2*z
                val += (b-a)/2 * (_tint(np.array([ta,tb]),ss)[0] @ wz)
            A[j,i] = val/np.sqrt(ds*dt)
    return A


"""Return coefficients of P_n f and squared L2 projection error."""
def proj(f, n, order=24):
    ds = 4/n
    x, w = _quad(1, 5, n, order)
    v = np.broadcast_to(np.asarray(f(x), dtype=float), x.shape)
    coef = np.sum(w*v, axis=1)/np.sqrt(ds)
    f2 = float(np.sum(w*v*v))
    err2 = max(0.0, f2 - float(coef @ coef))
    return coef, err2


"""Return e_j coefficients of T(g), for smooth integrable g on [1,5]."""
def src(g, m, cells=512, order=12, block=384):
    x, w = _quad(1, 5, cells, order)
    xx = x.ravel()
    ww = w.ravel()*np.asarray(g(xx), dtype=float)
    if ww.shape != xx.shape:
        raise ValueError('g must return a vector matching its input')
    edges = np.linspace(0, 5, m+1)
    y = np.zeros(m)
    for i in range(0, len(xx), block):
        y += _tint(edges, xx[i:i+block]) @ ww[i:i+block]
    return y/np.sqrt(5/m)


"""Return coefficients of T(g), g(s)=(s-1)^(-a) in L1 but not L2.
    Change of variables s=1+4u^(1/(1-a)) cancels the singularity.
    The transformed integral is evaluated by midpoint quadrature on u.
"""
def sing(m, a=0.9, nq=4096, block=384):
    if not 0.5 <= a < 1:
        raise ValueError('Require 0.5 <= a < 1')
    q = 1/(1-a)
    u = (np.arange(nq)+0.5)/nq
    ss = 1 + 4*u**q
    weight = q*4**(1-a)/nq
    edges = np.linspace(0, 5, m+1)
    y = np.zeros(m)
    for i in range(0, nq, block):
        y += weight*_tint(edges, ss[i:i+block]).sum(axis=1)
    return y/np.sqrt(5/m)


"""Return e_j coefficients of a supplied physical discrepancy xi(t)."""
def obs(xi, m, order=20):
    dt = 5/m
    x, w = _quad(0, 5, m, order)
    v = np.broadcast_to(np.asarray(xi(x), dtype=float), x.shape)
    return np.sum(w*v, axis=1)/np.sqrt(dt)


"""Project one fine-grid white noise onto a nested coarser grid.
    master has independent N(0,1) coordinates in the finest e_j basis.
"""
def wn(m, master):
    z = np.asarray(master, dtype=float).reshape(-1)
    if z.size % m:
        raise ValueError('The finest observation dimension must divide by m')
    r = z.size//m
    return z.reshape(m, r).sum(axis=1)/np.sqrt(r)


"""Discrete observation of one CONTINUOUS Fredholm problem.
    A_ji=<T phi_i,e_j>, x_true=<f_true,phi_i>, b_clean=<Tf_true,e_j>.
    xi_disc=b_clean-A@x_true approximates Q_m T(I-P_n)f_true.
    xi_coef can supply the projection Q_m xi; otherwise xi(t) is projected.
    The likelihood uses b=A x + sigma*N(0,I_m), ignoring both errors.
"""
def construct_problem(n, m, sigma, f_true, xi=None, n_ref=512, seed=1234,
                      *, op_order=16, data_order=12, noise_std=None, xi_coef=None):
    n, m = int(n), int(m)
    if n < 1 or m < 1 or sigma < 0:
        raise ValueError('Require positive dimensions and sigma>=0')
    ds, dt = 4/n, 5/m
    A = mat(n, m, order=op_order)
    x_true, e2 = proj(f_true, n)
    b_clean = src(f_true, m, cells=n_ref, order=data_order)
    xi_disc = b_clean - A @ x_true
    if xi_coef is not None:
        xi_phys = np.asarray(xi_coef, dtype=float)
    elif xi is None:
        xi_phys = np.zeros(m)
    else:
        xi_phys = obs(xi, m)
    if xi_phys.shape != (m,):
        raise ValueError('xi_coef must have shape (m,)')
    if noise_std is None:
        noise_std = np.random.default_rng(seed).standard_normal(m)
    else:
        noise_std = np.asarray(noise_std, dtype=float)
    if noise_std.shape != (m,):
        raise ValueError('noise_std must have shape (m,)')
    noise = sigma*noise_std
    b = b_clean + xi_phys + noise
    return dict(A=A, b=b, b_clean=b_clean, xi_disc=xi_disc,
                xi_phys=xi_phys, noise=noise, x_true=x_true,
                proj_err2=e2, s=1+(np.arange(n)+0.5)*ds,
                t=(np.arange(m)+0.5)*dt, ds=ds, dt=dt,
                sigma=float(sigma))


# Long-name aliases retained for compatibility with previous notebooks.
fredholm_kernel = kernel
assemble_forward = mat
project_parameter = proj
project_forward_source = src
project_singular_source = sing