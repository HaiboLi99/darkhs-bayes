"""2D Poisson inverse-source model in orthonormal Fourier-sine coordinates.

Working PDE: -Delta u = 2*pi**2*f on Omega=(0,1)^2, u|boundary=0.
True PDE:    same forcing, but u(1,y)=beta*sin(pi*y), other sides zero.
T psi_jk = s_jk psi_jk, psi_jk=2*sin(j*pi*x)*sin(k*pi*y),
s_jk=2/(j**2+k**2). All data/parameter coefficients use this L2 basis.

A diagonal spectrum is stored, not a dense (M*M) x (M*M) matrix.
The noise is iid N(0,1) in the Fourier-sine observation coordinates.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.fft import dstn

PI = np.pi


def truth(x, y):
    """Smooth two-component 2D true source, supports NumPy broadcasting."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return (np.sin(PI*x)*np.sin(PI*y) *
            (4*np.exp(-((x-0.3)**2+(y-0.6)**2)/(0.1**2))
             -3.0*np.exp(-((x-0.8)**2+(y-0.4)**2)/(0.2**2))))


def harmonic(x, y, beta=0.1):
    """Harmonic mismatch induced by u(1,y)=beta*sin(pi*y)."""
    return beta*np.sinh(PI*np.asarray(x))/np.sinh(PI)*np.sin(PI*np.asarray(y))


def spectrum(M):
    """Return s_jk=2/(j*j+k*k), shape (M,M), with j,k starting at 1."""
    M = int(M)
    if M < 1:
        raise ValueError('M must be a positive integer')
    j = np.arange(1, M+1, dtype=float)
    return 2.0/(j[:, None]**2+j[None, :]**2)


def mat(M):
    """Diagonal forward operator coefficients; NEVER creates a dense matrix.

    Returns 1D diagonal values in C-order flattened (j,k) indexing.
    For coefficients c, the working model is b=svals*c.
    """
    return spectrum(M).ravel()


def proj(f, M, ref_M=None, order_norm=100):
    """Fourier-sine projection coefficients and squared continuous L2 error.

    The source coefficients are computed by DST-I quadrature on an independent
    finer interior grid (ref_M >= M+1). The continuous L2 norm is evaluated
    separately using tensor-product Gauss quadrature. f must broadcast on (x,y).
    The quadrature errors are negligible for the smooth Gaussian-bump truth.
    """
    M = int(M)
    if ref_M is None:
        ref_M = max(2*M, 256)
    ref_M = int(ref_M)
    if M < 1 or ref_M <= M or order_norm < 2:
        raise ValueError('Require M>=1, ref_M>M and order_norm>=2')
    z = np.arange(1, ref_M+1, dtype=float)/(ref_M+1)
    vals = np.asarray(f(z[:, None], z[None, :]), dtype=float)
    if vals.shape != (ref_M, ref_M):
        raise ValueError('f must broadcast over (ref_M,ref_M)')
    # 2D orthonormal sine coefficients:
    # c_jk ~= 2/(ref_M+1)**2 * sum_ih f_i,h sin(j*pi*x_i)sin(k*pi*y_h).
    # dstn(type=1,norm="ortho") = 2/(ref_M+1) times the double sum.
    cref = dstn(vals, type=1, norm='ortho')/(ref_M+1)
    coef = np.ascontiguousarray(cref[:M, :M]).ravel()

    # Independent tensor Gauss rule for squared L2 norm.
    t, wt = leggauss(int(order_norm))
    x = (t+1)/2
    w = wt/2
    fv = np.asarray(f(x[:, None], x[None, :]), dtype=float)
    if fv.shape != (order_norm, order_norm):
        raise ValueError('f must broadcast over Gaussian quadrature nodes')
    norm2 = float(np.einsum('i,j,ij->', w, w, fv*fv))
    err2 = max(0.0, norm2-float(np.dot(coef, coef)))
    return coef, err2


def obs(M, beta=0.1):
    """Exact Fourier-sine projection of harmonic boundary discrepancy.
    xi_jk=beta*(-1)^(j+1)*j/[pi*(j*j+1)] if k=1, and zero otherwise.
    """
    M = int(M)
    if M < 1:
        raise ValueError('M must be positive')
    c = np.zeros((M, M), dtype=float)
    j = np.arange(1, M+1, dtype=float)
    parity = np.where(np.arange(M) % 2 == 0, 1.0, -1.0)
    c[:, 0] = float(beta)*parity*j/(PI*(j*j+1))
    return c.ravel()


def wn(M, master):
    """Restrict one finest-basis white-noise sample to the first M x M modes.

    In a nested Fourier-sine basis the coefficients are selected directly;
    unlike piecewise-constant cell bases, NO averaging is needed.
    """
    master = np.asarray(master, dtype=float)
    if master.ndim != 2 or master.shape[0] < M or master.shape[1] < M:
        raise ValueError('master must be a 2D array of at least (M,M)')
    return np.ascontiguousarray(master[:M, :M]).ravel()


def field(coef, M=None, stride=1):
    """Reconstruct physical field on interior DST-I nodes from L2 coefficients.

    Returns grid coordinates and field F(x_i,y_j). stride subsamples the
    reconstructed field for plotting (full transform is still performed).
    """
    coef = np.asarray(coef, dtype=float)
    if M is None:
        M = int(round(np.sqrt(coef.size)))
    if coef.size != M*M or stride < 1:
        raise ValueError('coef must contain M*M entries and stride>=1')
    c = coef.reshape(M, M)
    # 2D orthonormal DST-I basis gives transform factor 2/(M+1).
    out = (M+1)*dstn(c, type=1, norm='ortho')
    idx = np.arange(0, M, stride)
    xy = (idx+1)/(M+1)
    return xy, out[np.ix_(idx, idx)]


def point_std(cov_diag, M=None, coords=None):
    """Pointwise posterior marginal standard deviation at chosen x,y nodes.

    For psi_jk=2 sin(j*pi*x)sin(k*pi*y),
      var[f(x,y)|b]=sum_{j,k} ceig_jk * psi_jk(x,y)**2.
    Returns a square (len(coords),len(coords)) array, no dense covariance.
    """
    d = np.asarray(cov_diag, dtype=float)
    if M is None:
        M = int(round(np.sqrt(d.size)))
    if d.size != M*M:
        raise ValueError('cov_diag must contain M*M entries')
    if coords is None:
        coords = np.arange(1, M+1)/(M+1)
    coords = np.asarray(coords, dtype=float)
    j = np.arange(1, M+1, dtype=float)
    b2 = 2*np.sin(PI*coords[:, None]*j[None, :])**2
    var = (b2 @ d.reshape(M, M)) @ b2.T
    return np.sqrt(np.maximum(var, 0.0))


def construct_problem(M, sigma, f_true=truth, *, beta=0.1,
                      mode='full', seed=2026, noise_std=None,
                      ref_M=None, norm_order=100, x_coef=None,
                      proj_err2=None):
    """Construct one continuous 2D PDE experiment in spectral coordinates.

    mode='full' / 'correct': true and working PDE use zero boundary data.
    mode='mismatch' / 'wrong': true PDE uses u(1,y)=beta*sin(pi*y),
                             but inversion still uses homogeneous T.

    Returns a Fredholm-like dictionary, except the forward operator is
    stored as 1D 'svals' / 'A_diag', NOT a dense matrix 'A'.
    The observation is b=svals*x_true+xi_phys+sigma*z.
    xi_disc=0 exactly: spectral Galerkin projection commutes with T.
    """
    M = int(M)
    sigma = float(sigma)
    if M < 1 or not np.isfinite(sigma) or sigma < 0:
        raise ValueError('Require integer M>=1 and finite sigma>=0')
    if not np.isfinite(beta):
        raise ValueError('Require finite beta')
    if mode not in ('full', 'correct', 'mismatch', 'wrong'):
        raise ValueError("mode must be 'full', 'correct', 'mismatch', or 'wrong'")
    svals = mat(M)
    if x_coef is None:
        x_true, e2 = proj(f_true, M, ref_M=ref_M, order_norm=norm_order)
    else:
        x_true = np.asarray(x_coef, dtype=float).reshape(-1)
        if x_true.size != M*M or proj_err2 is None:
            raise ValueError('x_coef must have M*M entries and proj_err2 be given')
        e2 = float(proj_err2)
    b_clean = svals*x_true
    xi_phys = (obs(M, beta) if mode in ('mismatch', 'wrong')
               else np.zeros(M*M, dtype=float))
    if noise_std is None:
        z = np.random.default_rng(seed).standard_normal(M*M)
    else:
        z = np.asarray(noise_std, dtype=float).reshape(-1)
    if z.size != M*M:
        raise ValueError('noise_std must have length M*M')
    noise = sigma*z
    b = b_clean+xi_phys+noise
    return dict(M=M, n=M*M, svals=svals, A_diag=svals,
                b=b, b_clean=b_clean, x_true=x_true,
                xi_phys=xi_phys, xi_disc=np.zeros(M*M),
                noise=noise, noise_std=z, proj_err2=e2,
                sigma=sigma, beta=float(beta), mode=mode,
                x=np.arange(1, M+1)/(M+1))


# Familiar aliases from the previous problem modules.
assemble_forward = mat
project_parameter = proj
project_boundary_error = obs
