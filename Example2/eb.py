"""Empirical Bayes for the prior N(0, lam * A.T @ A).
For an SVD A=U diag(s) V.T, let z=U.T @ b and alpha=sigma**2/lam. Then
    ell(alpha) = 1/2 sum_j [-log(1+s_j**4/alpha)
                       + (z_j/sigma)**2 * (s_j**4/(s_j**4+alpha))].
Only nonzero singular directions enter the sum.
Because the marginal likelihood need not be unimodal, optimization uses
an evenly spaced grid in log(alpha), followed by local bounded refinements around *every* detected grid local maximum and the two endpoints.
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit


class EBLikelihood:
    """Store the singular values and projected observations once."""

    def __init__(self, prob, *, svd=None, rank_tol=0.0):
        A = np.asarray(prob['A'], dtype=float)
        b = np.asarray(prob['b'], dtype=float).reshape(-1)
        sigma = float(prob['sigma'])
        if A.ndim != 2 or b.shape != (A.shape[0],):
            raise ValueError("Invalid A or b dimensions")
        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
            raise ValueError("A and b must be finite")
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be positive and finite")
        if rank_tol < 0 or not np.isfinite(rank_tol):
            raise ValueError("rank_tol must be nonnegative and finite")

        if svd is None:
            U, s, Vt = np.linalg.svd(A, full_matrices=False)
        else:
            U, s, Vt = svd
            U, s, Vt = (np.asarray(v, dtype=float) for v in (U, s, Vt))
        if (s.ndim != 1 or U.shape != (A.shape[0], s.size)
                or Vt.shape != (s.size, A.shape[1])):
            raise ValueError("Invalid thin-SVD shapes")
        if np.any(~np.isfinite(s)) or np.any(s < 0):
            raise ValueError("Singular values must be finite and nonnegative")
        if np.any(~np.isfinite(U)):
            raise ValueError("U must be finite")

        # Default: include all strictly positive computed singular values.
        # Positive rank_tol is an *absolute* user-supplied numerical cutoff.
        keep = s > rank_tol
        if not np.any(keep):
            raise ValueError("No positive singular values above rank_tol")
        self.s = s[keep].copy()
        self.z = (U.T @ b)[keep]
        self.sigma = sigma
        self.rank = int(self.s.size)
        self._log_s4 = 4.0 * np.log(self.s)
        self._z2 = np.square(self.z / sigma)

    def loglike_alpha(self, alpha):
        """Log dP^lambda/dP0, with alpha=sigma**2/lam, at the observed b."""
        alpha = float(alpha)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        return self._loglike_logalpha(np.log(alpha))

    def loglike_lambda(self, lam):
        """Same log evidence parameterized by the prior scale lambda."""
        lam = float(lam)
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError("lam must be finite and positive")
        # log(alpha) = 2 log(sigma) - log(lam); avoid unnecessary squaring.
        return self._loglike_logalpha(2.0 * np.log(self.sigma) - np.log(lam))

    def _loglike_logalpha(self, logalpha):
        lr = self._log_s4 - logalpha
        # log(1+exp(lr)) and exp(lr)/(1+exp(lr)), computed without overflow.
        return float(0.5 * np.sum(-np.logaddexp(0.0, lr)
                                  + self._z2 * expit(lr)))

    def estimate(self, *, alpha_bounds=None, lambda_bounds=None,
                 grid_size=161, xatol=1e-9):
        """Numerically maximize evidence over a positive compact interval.

        Pass one of:
          alpha_bounds=(a,b), matching the manuscript definition, or
          lambda_bounds=(lmin,lmax), convenient across many sigma values.
        By default lambda is restricted to [1e-12, 1e6].

        Returns a dict with alpha_hat, lam_hat, loglik, bound indicators,
        and the coarse evidence profile (for optional diagnostic plotting).
        """
        if alpha_bounds is not None and lambda_bounds is not None:
            raise ValueError("Provide only one of alpha_bounds / lambda_bounds")
        if alpha_bounds is None:
            if lambda_bounds is None:
                lambda_bounds = (1e-12, 1e6)
            self._check_bounds(lambda_bounds, "lambda_bounds")
            lo, hi = map(float, lambda_bounds)
            # alpha is decreasing in lambda
            alpha_bounds = (self.sigma**2 / hi, self.sigma**2 / lo)
        else:
            self._check_bounds(alpha_bounds, "alpha_bounds")
            lo, hi = map(float, alpha_bounds)
            lambda_bounds = (self.sigma**2 / hi, self.sigma**2 / lo)
        self._check_bounds(alpha_bounds, "alpha_bounds")
        if int(grid_size) != grid_size or grid_size < 5:
            raise ValueError("grid_size must be an integer >= 5")
        grid_size = int(grid_size)

        logs = np.linspace(np.log(alpha_bounds[0]), np.log(alpha_bounds[1]),
                           grid_size)
        vals = np.array([self._loglike_logalpha(t) for t in logs])
        if not np.all(np.isfinite(vals)):
            raise FloatingPointError("Log evidence is nonfinite; check input scales")

        # Always retain both endpoints. Refine every grid maximum including
        # a sampled interior maximum, not just the best one.
        candidates = [(vals[0], logs[0]), (vals[-1], logs[-1])]
        local = np.flatnonzero((vals[1:-1] >= vals[:-2]) &
                               (vals[1:-1] >= vals[2:])) + 1
        for j in local:
            res = minimize_scalar(
                lambda t: -self._loglike_logalpha(t),
                bounds=(logs[j-1], logs[j+1]), method='bounded',
                options={'xatol': xatol}
            )
            if res.success and np.isfinite(res.fun):
                candidates.append((-float(res.fun), float(res.x)))
        # Also refine the best sampled interval in case the optimum sits
        # between grid points without an interior sampled local maximum.
        i = int(np.argmax(vals))
        if 0 < i < grid_size-1 and i not in local:
            res = minimize_scalar(lambda t: -self._loglike_logalpha(t),
                                  bounds=(logs[i-1], logs[i+1]),
                                  method='bounded', options={'xatol': xatol})
            if res.success and np.isfinite(res.fun):
                candidates.append((-float(res.fun), float(res.x)))
        ell, logalpha = max(candidates, key=lambda p: p[0])
        alpha_hat = float(np.exp(logalpha))
        lam_hat = float(self.sigma**2 / alpha_hat)
        tol = 1e-7 * max(1.0, abs(logs[-1] - logs[0]))
        boundary = ('lower' if logalpha <= logs[0]+tol else
                    'upper' if logalpha >= logs[-1]-tol else 'interior')
        return dict(alpha_hat=alpha_hat, lam_hat=lam_hat, loglik=float(ell),
                    boundary=boundary, rank=self.rank,
                    alpha_bounds=tuple(map(float, alpha_bounds)),
                    lambda_bounds=tuple(map(float, lambda_bounds)),
                    grid_alpha=np.exp(logs), grid_loglik=vals)

    @staticmethod
    def _check_bounds(bounds, name):
        if (len(bounds) != 2 or not all(np.isfinite(v) and v > 0 for v in bounds)
                or bounds[0] >= bounds[1]):
            raise ValueError(f"{name} must satisfy 0 < lower < upper < infinity")


def estimate_lambda(prob, *, svd=None, alpha_bounds=None,
                    lambda_bounds=None, grid_size=161, rank_tol=0.0):
    """Convenience entry point: estimate EB lambda directly from prob.

    Example:
        svd = np.linalg.svd(prob['A'], full_matrices=False)
        eb = estimate_lambda(prob, svd=svd, lambda_bounds=(1e-12, 1e6))
        post = compute_posterior(prob, eb['lam_hat'], svd=svd)
    """
    eb = EBLikelihood(prob, svd=svd, rank_tol=rank_tol)
    return eb.estimate(alpha_bounds=alpha_bounds,
                       lambda_bounds=lambda_bounds, grid_size=grid_size)


def log_evidence(prob, alpha, *, svd=None, rank_tol=0.0):
    """Evaluate the manuscript's log marginal likelihood at positive alpha."""
    return EBLikelihood(prob, svd=svd, rank_tol=rank_tol).loglike_alpha(alpha)
