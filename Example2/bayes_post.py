"""SVD posterior for the data-adaptive Gaussian prior N(0,lam*A.T@A).
Uses orthonormal input/output coordinates. 
"""
import numpy as np


def compute_posterior(prob, lam, return_covariance=False, *, svd=None):
    """Posterior mean and covariance diagonal/trace for one observed dataset.

    prob must contain 'A', 'b', 'sigma'. The optional SVD=(U,s,Vt)
    can be reused across experiments with the same A.
    """
    A = np.asarray(prob['A'], dtype=float)
    b = np.asarray(prob['b'], dtype=float).reshape(-1)
    sigma = float(prob['sigma'])
    if A.ndim != 2 or b.shape != (A.shape[0],):
        raise ValueError('Invalid A or b dimensions')
    if not (np.isfinite(sigma) and np.isfinite(lam) and sigma > 0 and lam > 0):
        raise ValueError('Require finite sigma>0 and lam>0')
    if svd is None:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
    else:
        U, s, Vt = svd
    if U.shape != (A.shape[0], len(s)) or Vt.shape != (len(s), A.shape[1]):
        raise ValueError('Invalid SVD shapes')
    alpha = sigma**2 / lam
    s2 = s*s
    den = s2*s2 + alpha
    filt = s2*s / den
    ceig = sigma**2*s2 / den
    mean = Vt.T @ (filt*(U.T @ b))
    cdiag = (Vt.T**2) @ ceig
    out = dict(mean=mean, cov_diag=cdiag, cov_trace=float(ceig.sum()),
               singular_values=s, cov_eigenvalues=ceig, alpha=alpha)
    if return_covariance:
        out['covariance'] = (Vt.T * ceig) @ Vt
    return out


def response(svd, db, sigma, lam):
    """Posterior mean response to an additive perturbation of observation data."""
    U, s, Vt = svd
    alpha = sigma**2/lam
    return Vt.T @ ((s**3/(s**4+alpha))*(U.T @ db))


def w2_dirac(post, x, err2=0.0):
    """W2(posterior,delta_f) including squared projection error of f."""
    err_sq = np.linalg.norm(post['mean']-x)**2 + post['cov_trace'] + err2
    return float(np.sqrt(max(0.0, err_sq)))


response_to_data = response