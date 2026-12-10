"""Empirical Bayes for the data-adaptive Gaussian prior N(0, lambda*T^*T).

Supports TWO forward-operator representations, without constructing a dense
matrix in the Fourier--sine Poisson example:

1) problem['A'] is a dense output-by-parameter matrix (Fredholm/nonlocal).
   Provide a thin SVD (U,s,Vt) to reuse an existing factorization.
2) problem['svals'] is a diagonal forward spectrum (2D Poisson).  The
   singular directions coincide with the data coordinates: z=problem['b'].

For alpha=sigma**2/lambda, the log evidence relative to pure-noise law is

 ell(alpha) = 0.5 * sum_i [ -log(1+s_i**4/alpha)
                 + (z_i**2/sigma**2) * s_i**4/(s_i**4+alpha) ].

For an exact diagonal model, equal singular values are grouped, WITHOUT
truncating the spectrum.  This reduces work for large 2D Fourier grids.

EB searches in log(alpha) on a compact positive interval, checking both
endpoints and refining all detected local maxima.  A finite grid is not an
absolute certificate of global optimality for arbitrary nonconvex evidence.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit


class EBLikelihood:
    """Reusable log-evidence object for diagonal or matrix forward models."""

    def __init__(self, prob, *, svd=None, rank_tol=0.0):
        sigma = float(prob['sigma'])
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError('sigma must be positive and finite')
        if not np.isfinite(rank_tol) or rank_tol < 0:
            raise ValueError('rank_tol must be finite and nonnegative')

        b = np.asarray(prob['b'], dtype=float).reshape(-1)
        if not np.all(np.isfinite(b)):
            raise ValueError('Observed data must be finite')

        if 'svals' in prob:
            if svd is not None:
                raise ValueError('No SVD is required for a diagonal operator')
            s = np.asarray(prob['svals'], dtype=float).reshape(-1)
            if s.shape != b.shape:
                raise ValueError('svals and b must have the same length')
            z = b
            self.diagonal = True
        elif 'A' in prob:
            A = np.asarray(prob['A'], dtype=float)
            if A.ndim != 2 or A.shape[0] != b.size:
                raise ValueError('A must be a 2D matrix with one row per datum')
            if not np.all(np.isfinite(A)):
                raise ValueError('A contains nonfinite entries')
            if svd is None:
                U, s, Vt = np.linalg.svd(A, full_matrices=False)
            else:
                U, s, Vt = (np.asarray(v, dtype=float) for v in svd)
            if (s.ndim != 1 or U.shape != (A.shape[0], s.size)
                    or Vt.shape != (s.size, A.shape[1])):
                raise ValueError('Invalid thin SVD dimensions')
            if not np.all(np.isfinite(U)):
                raise ValueError('Nonfinite singular vectors')
            z = U.T @ b
            self.diagonal = False
        else:
            raise KeyError("Provide either problem['svals'] or problem['A']")

        if s.ndim != 1 or not np.all(np.isfinite(s)) or np.any(s < 0):
            raise ValueError('Singular values must be finite and nonnegative')
        keep = s > rank_tol
        if not np.any(keep):
            raise ValueError('No positive singular values above rank_tol')
        s = s[keep]
        z2 = (z[keep] / sigma)**2
        self.sigma = sigma
        self.rank = s.size

        if self.diagonal:
            # Repeated j**2+k**2 (including swapping j/k) have identical s.
            # The sums are EXACT for the discrete spectral model.
            unique, inverse, counts = np.unique(
                s, return_inverse=True, return_counts=True)
            z2 = np.bincount(inverse, weights=z2, minlength=unique.size)
            s = unique
            weights = counts.astype(float)
        else:
            weights = np.ones_like(s)

        self.spectral_groups = s.size
        self._logs4 = 4 * np.log(s)
        self._multiplicity = weights
        self._z2sum = z2

    def _loglike_logalpha(self, t):
        u = self._logs4 - t
        return float(0.5 * np.sum(
            -self._multiplicity * np.logaddexp(0.0, u)
            + self._z2sum * expit(u)))

    def loglike_alpha(self, alpha):
        alpha = float(alpha)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('alpha must be positive and finite')
        return self._loglike_logalpha(np.log(alpha))

    def loglike_lambda(self, lam):
        lam = float(lam)
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError('lambda must be positive and finite')
        return self._loglike_logalpha(2 * np.log(self.sigma) - np.log(lam))

    @staticmethod
    def _validate_bounds(bounds, name):
        if (bounds is None or len(bounds) != 2 or
            any(not np.isfinite(v) or v <= 0 for v in bounds) or
            bounds[0] >= bounds[1]):
            raise ValueError(f'{name} requires 0 < lower < upper < infinity')

    def estimate(self, *, alpha_bounds=None, lambda_bounds=None,
                 grid_size=121, xatol=1e-9):
        """Return EB alpha/lambda estimates plus diagnostic evidence grid."""
        if alpha_bounds is not None and lambda_bounds is not None:
            raise ValueError('Choose alpha_bounds or lambda_bounds, not both')
        if alpha_bounds is None:
            if lambda_bounds is None:
                lambda_bounds = (1e-12, 1e6)
            self._validate_bounds(lambda_bounds, 'lambda_bounds')
            lo, hi = map(float, lambda_bounds)
            alpha_bounds = (self.sigma**2 / hi, self.sigma**2 / lo)
        else:
            self._validate_bounds(alpha_bounds, 'alpha_bounds')
            lo, hi = map(float, alpha_bounds)
            lambda_bounds = (self.sigma**2 / hi, self.sigma**2 / lo)
        self._validate_bounds(alpha_bounds, 'alpha_bounds')
        if int(grid_size) != grid_size or grid_size < 5:
            raise ValueError('grid_size must be an integer >= 5')
        logs = np.linspace(np.log(alpha_bounds[0]),
                           np.log(alpha_bounds[1]), int(grid_size))
        vals = np.asarray([self._loglike_logalpha(t) for t in logs])
        if not np.all(np.isfinite(vals)):
            raise FloatingPointError('Nonfinite marginal evidence; check scales')
        candidates = [(vals[0], logs[0]), (vals[-1], logs[-1])]
        candidates += list(zip(vals, logs))  # never discard a grid maximum
        local = np.flatnonzero((vals[1:-1] >= vals[:-2]) &
                               (vals[1:-1] >= vals[2:])) + 1
        for j in local:
            res = minimize_scalar(lambda t: -self._loglike_logalpha(t),
                                  method='bounded',
                                  bounds=(logs[j-1], logs[j+1]),
                                  options={'xatol': xatol})
            if res.success and np.isfinite(res.fun):
                candidates.append((-float(res.fun), float(res.x)))
        ell, tmax = max(candidates, key=lambda a: a[0])
        alpha_hat = float(np.exp(tmax))
        lam_hat = float(self.sigma**2 / alpha_hat)
        tol = 1e-7 * max(1.0, abs(logs[-1]-logs[0]))
        boundary = ('lower' if tmax <= logs[0] + tol else
                    'upper' if tmax >= logs[-1] - tol else 'interior')
        return dict(lam_hat=lam_hat, alpha_hat=alpha_hat,
                    loglik=float(ell), rank=int(self.rank),
                    spectral_groups=int(self.spectral_groups),
                    boundary=boundary,
                    lambda_bounds=tuple(map(float, lambda_bounds)),
                    alpha_bounds=tuple(map(float, alpha_bounds)),
                    grid_alpha=np.exp(logs), grid_loglik=vals)


def estimate_lambda(prob, *, svd=None, alpha_bounds=None,
                    lambda_bounds=None, grid_size=121, rank_tol=0.0):
    """Estimate lambda from data; supports 'A' (SVD) and 'svals' (diagonal)."""
    obj = EBLikelihood(prob, svd=svd, rank_tol=rank_tol)
    return obj.estimate(alpha_bounds=alpha_bounds,
                        lambda_bounds=lambda_bounds, grid_size=grid_size)


def log_evidence(prob, alpha, *, svd=None, rank_tol=0.0):
    """Evaluate the finite-dimensional log marginal likelihood at alpha."""
    return EBLikelihood(prob, svd=svd,
                        rank_tol=rank_tol).loglike_alpha(alpha)
