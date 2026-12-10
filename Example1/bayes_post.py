"""SVD posterior for the DA-RKHS prior N(0,lambda*A.T@A)."""

import numpy as np


"""Compute one observed-data Gaussian posterior.
    Inputs: prob from fred_prob.construct_problem, prior scale lam>0.
    Optional svd=(U,s,Vt) reuses a decomposition of prob['A'].
    Returns posterior mean, diagonal/trace of covariance, and spectral data.
"""
def compute_posterior(prob, lam, return_covariance=False, *, svd=None):
    A = np.asarray(prob['A'], dtype=float)
    b = np.asarray(prob['b'], dtype=float).reshape(-1)
    sigma = float(prob['sigma'])
    if A.ndim != 2 or b.shape != (A.shape[0],):
        raise ValueError('Invalid A or b dimensions')
    if sigma <= 0 or lam <= 0:
        raise ValueError('Require sigma>0 and lam>0')
    if svd is None:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
    else:
        U, s, Vt = svd
    if U.shape != (A.shape[0], len(s)) or Vt.shape != (len(s), A.shape[1]):
        raise ValueError('Invalid SVD shapes')
    alpha = sigma**2/lam
    s2 = s*s
    d = s2*s2 + alpha
    filt = s2*s/d
    ceig = sigma**2*s2/d
    mean = Vt.T @ (filt*(U.T @ b))
    cdiag = (Vt.T**2) @ ceig
    out = dict(mean=mean, cov_diag=cdiag, cov_trace=float(ceig.sum()),
               singular_values=s, cov_eigenvalues=ceig, alpha=alpha)
    if return_covariance:
        out['covariance'] = (Vt.T*ceig) @ Vt
    return out


"""Posterior mean response to an additive observation perturbation db."""
def response(svd, db, sigma, lam):
    U, s, Vt = svd
    alpha = sigma**2/lam
    return Vt.T @ ((s**3/(s**4+alpha))*(U.T @ db))


"""W2 from posterior on X_n (embedded in X) to delta_f.
    x are the orthogonal projection coefficients of f, and err2=||(I-P_n)f||^2. 
"""
def w2_dirac(post, x, err2=0.0):
    return float(np.sqrt(max(0.0, np.linalg.norm(post['mean']-x)**2
                             + post['cov_trace'] + err2)))


# Compatibility alias
response_to_data = response