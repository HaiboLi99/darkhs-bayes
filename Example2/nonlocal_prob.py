"""Nonlocal diffusion kernel learning with data-adaptive exploration measure.
Parameter basis: phi_l = 1_{I_l}/sqrt(w_l*ds).
Observation basis: e_{k,j} = sqrt(N/dx)*1_{J_j} in component k.
All coordinates are orthonormal; white noise is iid N(0,1) in e_{k,j}.

The exploration density is calculated from the random probes as in the
Li--Lu discretization, then made piecewise constant on each parameter cell.
For joint-mesh theory, rho_h is an approximation to a *fixed* continuous rho;
recomputing a mesh-dependent weight is not itself an exact fixed-space theorem.

A uses analytic integrals in s (Gaussian/error functions) and Gaussian
quadrature in x. Reference observations b_clean are evaluated independently
using composite Gaussian quadrature in s and x.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erf


# Gaussian-bump probe configuration used in the pilot experiments.
WIDTHS = (0.018, 0.035, 0.055, 0.09)


def truth(s):
    """True convolution kernel phi_3 from the reference paper."""
    return -2.0 * np.sin(6.0 * np.pi * np.asarray(s))**3


def probes(N=30, seed=121119, widths=WIDTHS):
    """Draw N fixed smooth probes, u_k(y)=sum_r a[k,r]*Gaussian(y;c[k,r],l[r]).

    Fix this object across noise levels and spatial refinements.
    A single nontrivial Gaussian bump yields an infinite-rank continuous
    nonlocal-diffusion operator (although any discrete matrix has finite rank).
    """
    if N < 1:
        raise ValueError('N must be positive')
    widths = np.asarray(widths, dtype=float)
    if widths.ndim != 1 or widths.size == 0 or np.any(widths <= 0):
        raise ValueError('widths must be a nonempty sequence of positive numbers')
    rng = np.random.default_rng(seed)
    ctr = rng.uniform(-0.25, 1.25, size=(N, widths.size))
    amp = rng.standard_normal((N, widths.size))
    return dict(amp=amp, ctr=ctr, widths=widths, N=int(N), seed=seed)


def u(y, par):
    """Evaluate every probe on arbitrary real y; result shape (N, *y.shape)."""
    y = np.asarray(y, dtype=float)
    flat = y.reshape(-1)
    a, c, ell = par['amp'], par['ctr'], par['widths']
    out = np.zeros((par['N'], flat.size), dtype=float)
    for r, w in enumerate(ell):
        out += a[:, r, None] * np.exp(-0.5*((flat[None, :] - c[:, r, None])/w)**2)
    return out.reshape((par['N'],) + y.shape)


def g(x, s, par):
    """Nonlocal feature g[u_k](x,s), shape (N, len(x), len(s))."""
    x = np.asarray(x, dtype=float).reshape(-1)
    s = np.asarray(s, dtype=float).reshape(-1)
    return (u(x[:, None] + s[None, :], par)
            + u(x[:, None] - s[None, :], par)
            - 2*u(x, par)[:, :, None])


def _quad(a, b, cells, order):
    """Composite Gauss nodes/weights on [a,b], shape (cells, order)."""
    if cells < 1 or order < 1:
        raise ValueError('cells and order must be positive')
    z, wz = leggauss(order)
    h = (b-a)/cells
    left = a + np.arange(cells)*h
    nodes = left[:, None] + 0.5*h*(1+z[None, :])
    weights = np.broadcast_to(0.5*h*wz[None, :], nodes.shape)
    return nodes, weights


def explore(par, n, J=200, floor=0.0):
    """Piecewise-constant exploration density w_l on n equal cells.

    Following Li--Lu, w_l is proportional to the empirical mean of
    abs(g[u_k](x_j,s_l)) over probes and equally weighted output samples.
    The normalization is sum_l w_l*ds = 1.

    floor is optional numerical safeguarding; keep 0 for the actual model.
    """
    n, J = int(n), int(J)
    if n < 1 or J < 1 or floor < 0:
        raise ValueError('Require n,J positive and floor>=0')
    x = (np.arange(J) + 0.5)/J
    s = (np.arange(n) + 0.5)/n
    raw = np.mean(np.abs(g(x, s, par)), axis=(0, 1))
    if floor:
        raw = np.maximum(raw, floor)
    if not np.all(np.isfinite(raw)) or np.any(raw <= 0):
        raise ValueError('Exploration density must be finite and positive on cells')
    ds = 1.0/n
    w = raw / (ds*raw.sum())
    return w


def _gint(x, edges, par):
    """Exact integral over each s cell of g[u_k](x,s) for Gaussian probes.

    Returns shape (N, len(x), len(edges)-1). x is arbitrary, including
    quadrature nodes; no midpoint approximation in the s integral.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    edges = np.asarray(edges, dtype=float)
    a, b = edges[:-1][None, None, :], edges[1:][None, None, :]
    ds = b-a
    out = np.zeros((par['N'], x.size, ds.shape[-1]), dtype=float)
    sq2 = np.sqrt(2.0)
    C = np.sqrt(np.pi/2.0)
    for r, width in enumerate(par['widths']):
        z = x[None, :, None] - par['ctr'][:, r, None, None]
        plus = width*C*(erf((z+b)/(sq2*width)) - erf((z+a)/(sq2*width)))
        minus = width*C*(erf((z-a)/(sq2*width)) - erf((z-b)/(sq2*width)))
        center = np.exp(-0.5*(z/width)**2)
        out += par['amp'][:, r, None, None]*(plus+minus-2*ds*center)
    return out


def mat(n, J, par, w=None, *, order_x=3, rho_J=200):
    """Galerkin A[(k,j),l] = <T phi_l,e_(k,j)>_Y.

    Y is normalized by 1/N, and X uses the piecewise exploration weight.
    """
    n, J = int(n), int(J)
    if w is None:
        w = explore(par, n, J=rho_J)
    w = np.asarray(w, dtype=float)
    if w.shape != (n,) or np.any(w <= 0):
        raise ValueError('w must be a positive vector of length n')
    dx, ds = 1.0/J, 1.0/n
    x, wx = _quad(0.0, 1.0, J, order_x)
    gint = _gint(x.ravel(), np.linspace(0.0, 1.0, n+1), par)
    # First integrate in x, after analytic integration in s.
    ints = np.einsum('kjon,jo->kjn',
                     gint.reshape(par['N'], J, order_x, n), wx,
                     optimize=True)
    A = ints / np.sqrt(par['N']*dx*w[None, None, :]*ds)
    return A.reshape(par['N']*J, n)


def proj(f, n, w, order=24):
    """Orthogonal projection into piecewise constants in L2(rho_h).

    Returns coefficients and squared L2(rho_h) projection error.
    """
    n = int(n)
    w = np.asarray(w, dtype=float)
    if w.shape != (n,) or np.any(w <= 0):
        raise ValueError('w must have positive length n')
    s, ws = _quad(0.0, 1.0, n, order)
    fs = np.asarray(f(s), dtype=float)
    if fs.shape != s.shape:
        raise ValueError('f must return an array matching its input')
    ds = 1.0/n
    coef = np.sum(ws*fs, axis=1)*np.sqrt(w/ds)
    f2 = float(np.sum(w[:, None]*ws*fs**2))
    err2 = max(0.0, f2 - float(coef @ coef))
    return coef, err2


def src(f, J, par, *, cells=64, order_s=8, order_x=3, block=64):
    """Reference coefficients <T f,e_(k,j)> from independent fine quadrature.

    This does not use the parameter discretization n or the Galerkin matrix A.
    """
    J = int(J)
    x, wx = _quad(0.0, 1.0, J, order_x)
    sx, sw = _quad(0.0, 1.0, cells, order_s)
    ss = sx.ravel()
    wt = sw.ravel()*np.asarray(f(ss), dtype=float)
    if wt.shape != ss.shape:
        raise ValueError('f must return a vector matching the quadrature nodes')
    xflat = x.ravel()
    out = np.zeros((par['N'], xflat.size))
    for i in range(0, ss.size, block):
        j = min(i+block, ss.size)
        out += np.einsum('kxs,s->kx', g(xflat, ss[i:j], par), wt[i:j], optimize=True)
    vals = np.einsum('kjo,jo->kj', out.reshape(par['N'], J, order_x), wx,
                     optimize=True)
    return (vals/np.sqrt(par['N']/J)).reshape(-1)


def wn(J, master):
    """Project a common white noise to nested observation partitions.

    master has shape (N,J_fine), one independent standard normal coefficient
    per probe and finest observation cell; J_fine must be divisible by J.
    """
    master = np.asarray(master, dtype=float)
    if master.ndim != 2 or master.shape[1] % J:
        raise ValueError('master must have shape (N,J_fine) with J|J_fine')
    ratio = master.shape[1]//J
    return (master.reshape(master.shape[0], J, ratio).sum(axis=2)
            /np.sqrt(ratio)).reshape(-1)


def construct_problem(n, J, sigma, f_true=truth, probe_set=None,
                      seed=121119, noise_seed=3702, *, rho_J=200,
                      op_order=3, data_cells=64, data_order=8,
                      noise_std=None, xi_coef=None, missing=None,
                      mode='full'):
    """Generate one Galerkin nonlocal inverse problem, same interface as Fredholm.

    mode='full'   : complete observations, optional additive xi_coef.
    mode='zero'   : zero *signal* in one output channel, but retain its noise;
                    keep the full working A (model-misspecification experiment).
    mode='drop'   : remove the missing channel from both data and A and
                    renormalize Y to average over remaining N-1 probes.

    missing is a zero-based probe index, or 'max' to select the channel with
    largest noiseless output energy. To compare modes, pass a fixed probe_set
    and the same noise_std realization. xi_coef, when supplied, is in the
    final orthonormal observation coordinates (after optional dropping).
    """
    n, J = int(n), int(J)
    if n < 1 or J < 1 or sigma < 0:
        raise ValueError('Require n,J positive and sigma>=0')
    if mode not in ('full', 'zero', 'drop'):
        raise ValueError("mode must be 'full', 'zero' or 'drop'")
    par = probes(seed=seed) if probe_set is None else probe_set
    N = par['N']
    w = explore(par, n, J=rho_J)
    A = mat(n, J, par, w=w, order_x=op_order)
    x_true, e2 = proj(f_true, n, w)
    b_clean = src(f_true, J, par, cells=data_cells, order_s=data_order,
                  order_x=op_order)

    if noise_std is None:
        noise_std = np.random.default_rng(noise_seed).standard_normal(N*J)
    else:
        noise_std = np.asarray(noise_std, dtype=float).reshape(-1)
    if noise_std.shape != (N*J,):
        raise ValueError(f'noise_std must have length N*J={N*J}')

    if missing == 'max':
        missing = int(np.argmax(np.linalg.norm(b_clean.reshape(N, J), axis=1)))
    if missing is not None and not (0 <= missing < N):
        raise ValueError('missing must be a zero-based probe index or max')
    if mode != 'full' and missing is None:
        raise ValueError('missing must be set for zero/drop modes')

    xi_phys = np.zeros(N*J)
    if mode == 'zero':
        part = slice(missing*J, (missing+1)*J)
        xi_phys[part] = -b_clean[part]
    if mode == 'drop':
        if N < 2:
            raise ValueError('Cannot drop the only probe')
        keep = np.ones(N, dtype=bool)
        keep[missing] = False
        factor = np.sqrt(N/(N-1))
        A = factor*A.reshape(N, J, n)[keep].reshape(-1, n)
        b_clean = factor*b_clean.reshape(N, J)[keep].reshape(-1)
        noise_std = noise_std.reshape(N, J)[keep].reshape(-1)
        xi_phys = np.zeros((N-1)*J)
    if xi_coef is not None:
        extra = np.asarray(xi_coef, dtype=float).reshape(-1)
        if extra.shape != xi_phys.shape:
            raise ValueError('xi_coef must match final observation dimension')
        xi_phys = xi_phys + extra

    xi_disc = b_clean - A@x_true
    noise = float(sigma)*noise_std
    b = b_clean + xi_phys + noise
    return dict(A=A, b=b, b_clean=b_clean, xi_disc=xi_disc,
                xi_phys=xi_phys, noise=noise, x_true=x_true,
                proj_err2=e2, w=w, rho_mass=w/n,
                s=(np.arange(n)+0.5)/n, x=(np.arange(J)+0.5)/J,
                ds=1.0/n, dx=1.0/J, n=n, J=J,
                N=N if mode != 'drop' else N-1,
                sigma=float(sigma), missing=missing, mode=mode,
                probe_set=par)


def values(coef, w, n=None):
    """Turn L2(rho_h) orthonormal coefficients into cellwise function values."""
    coef = np.asarray(coef, dtype=float)
    w = np.asarray(w, dtype=float)
    if n is None:
        n = w.size
    if coef.shape != (n,) or w.shape != (n,):
        raise ValueError('coef,w must each have n entries')
    return coef/np.sqrt(w/n)


# Aliases mirroring the Fredholm problem module.
make_probes = probes
assemble_forward = mat
project_parameter = proj
project_forward_source = src