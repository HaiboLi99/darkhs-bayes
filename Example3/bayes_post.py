"""Gaussian posterior for DA-RKHS prior N(0,lam*T.T@T).

Shared by dense Fredholm/nonlocal problems and diagonal spectral 2D Poisson.
Both parameter and observation coefficients are orthonormal in L2.

For the 2D Poisson problem use prob['svals'] (a diagonal spectrum), not a
million-by-million matrix. No Monte Carlo expectation is taken.
"""
import numpy as np


def compute_posterior(prob, lam, return_covariance=False, *, svd=None):
    """Compute Gaussian posterior mean and diagonal/trace of covariance.

    Diagonal mode: prob contains 'svals' (1D) and 'b'.
    Dense mode:    prob contains 'A' (2D) and 'b', optionally svd=(U,s,Vt).
    If return_covariance=True, disallow large diagonal matrices explicitly.
    """
    sigma = float(prob['sigma'])
    lam = float(lam)
    if not (np.isfinite(sigma) and np.isfinite(lam) and sigma > 0 and lam > 0):
        raise ValueError('Require finite sigma>0 and lam>0')
    alpha = sigma**2/lam

    if 'svals' in prob:
        if svd is not None:
            raise ValueError("No SVD is needed with prob['svals']")
        s = np.asarray(prob['svals'], dtype=float).reshape(-1)
        b = np.asarray(prob['b'], dtype=float).reshape(-1)
        if s.shape != b.shape or np.any(~np.isfinite(s)) or np.any(s < 0):
            raise ValueError('Invalid diagonal spectrum or observation coefficients')
        s2 = s*s
        den = s2*s2+alpha
        filt = s2*s/den
        ceig = sigma**2*s2/den
        mean = filt*b
        out = dict(mean=mean, cov_diag=ceig,
                   cov_trace=float(np.sum(ceig)),
                   singular_values=s, cov_eigenvalues=ceig, alpha=alpha)
        if return_covariance:
            if s.size > 4096:
                raise ValueError('Full covariance would be enormous; use cov_diag')
            out['covariance'] = np.diag(ceig)
        return out

    A = np.asarray(prob['A'], dtype=float)
    b = np.asarray(prob['b'], dtype=float).reshape(-1)
    if A.ndim != 2 or b.shape != (A.shape[0],):
        raise ValueError('Invalid A or b dimensions')
    if svd is None:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
    else:
        U, s, Vt = svd
    if U.shape != (A.shape[0], len(s)) or Vt.shape != (len(s), A.shape[1]):
        raise ValueError('Invalid SVD shapes')
    s2 = s*s
    den = s2*s2+alpha
    filt = s2*s/den
    ceig = sigma**2*s2/den
    mean = Vt.T @ (filt*(U.T @ b))
    cdiag = (Vt.T**2) @ ceig
    out = dict(mean=mean, cov_diag=cdiag,
               cov_trace=float(np.sum(ceig)),
               singular_values=s, cov_eigenvalues=ceig, alpha=alpha)
    if return_covariance:
        out['covariance'] = (Vt.T*ceig) @ Vt
    return out


def response(svd, db, sigma, lam):
    """Mean response to additive observations, for diagonal or dense operator.

    Pass the 1D diagonal spectrum for Poisson, or (U,s,Vt) for dense A.
    """
    sigma, lam = float(sigma), float(lam)
    if sigma <= 0 or lam <= 0:
        raise ValueError('Require sigma>0,lam>0')
    alpha = sigma**2/lam
    db = np.asarray(db, dtype=float).reshape(-1)
    if isinstance(svd, tuple) and len(svd) == 3:
        U, s, Vt = svd
        return Vt.T @ ((s**3/(s**4+alpha))*(U.T @ db))
    s = np.asarray(svd, dtype=float).reshape(-1)
    if s.shape != db.shape:
        raise ValueError('Diagonal spectrum and data must have matching shapes')
    return (s**3/(s**4+alpha))*db


def w2_dirac(post, x, err2=0.0):
    """W2(posterior,delta_f) including squared orthogonal projection residual."""
    x = np.asarray(x, dtype=float).reshape(-1)
    err_sq = (np.linalg.norm(post['mean']-x)**2
              + float(post['cov_trace'])+float(err2))
    return float(np.sqrt(max(0.0, err_sq)))


response_to_data = response
