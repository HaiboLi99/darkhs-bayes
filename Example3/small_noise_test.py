# %%
"""2D Poisson inverse-source problem: small-noise posterior experiments.

PDE: -Delta u = 2*pi**2*f in (0,1)^2.
Working boundary: u = 0 on the entire boundary.
True boundary (misspecified experiment): u(1,y) = beta*sin(pi*y),
with zero Dirichlet data on the other three edges.

The fixed observation discrepancy is the harmonic extension
  xi(x,y) = beta*sinh(pi*x)/sinh(pi)*sin(pi*y).
Both source and observation coefficients use the orthonormal 2D sine basis.
The forward operator is diagonal: s_jk = 2/(j*j+k*k).
No dense M**2 by M**2 matrices or SVDs are constructed.

Manuscript: lambda_sigma = sigma**(2*p), p=0,1,3/2.
In this code q=2*p, so q=0,2,3 and alpha=sigma**(2-q).
The continuous model, finite spectral space and standard Gaussian noise
realization are fixed as sigma decreases.

Five figures (in the style of the Fredholm/nonlocal experiments):
  1. Posterior mean norms for correct and wrong boundary (p=0).
  2. Three Wasserstein-to-Dirac posterior limits (p=0,1,3/2).
  3. Source reconstruction errors for correct/wrong boundary (p=0).
  4. Source reconstruction errors for p=1 and p=3/2 (wrong boundary).
  5. Boundary discrepancy amplification, with sigma**(-3/8) and
     sigma**(-1/2) reference slopes.

Requires poisson_prob.py and bayes_post.py in the same directory.
"""

import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from poisson_prob import construct_problem, obs, truth
from bayes_post import compute_posterior, response, w2_dirac

# Match the previous manuscript figures.
plt.rcParams['text.usetex'] = True
TITLE_SIZE = 15
LABEL_SIZE = 14
LEGEND_SIZE = 12
MARKER_SIZE = 4
LINE_WIDTH = 1.5


def lam_rule(sigma, q=0.0):
    """lambda_sigma=sigma**q, with q=2*p in the manuscript."""
    return float(sigma)**float(q)


def exact_amp(sigma, beta=0.1, M=None):
    """Closed-form ||d_{sigma,M}|| for lambda=1 (p=0).

    ||d||^2 = beta**2/(4*pi**2) * sum_{j=1}^M
              j**2/[1+sigma**2*(j**2+1)**4/16]**2.
    Use M=None only for an effectively converged large partial sum.
    """
    if M is None:
        M = max(2048, int(np.ceil(20*float(sigma)**(-0.25))))
    j = np.arange(1, int(M)+1, dtype=float)
    den = 1.0 + (float(sigma)**2/16.0)*(j*j+1.0)**4
    return abs(float(beta))/(2*np.pi)*np.linalg.norm(j/den)


def run(sigmas=None, M=1024, beta=0.1, qs=(0.0, 2.0, 3.0),
        noise_seed=2026, compare_full=True, ref_M=None,
        norm_order=100):
    """One source and one fixed boundary discrepancy, three prior scalings.

    Spectral truncation is M modes PER coordinate, total dimension M**2.
    'full' rows (when enabled) contain only q=0, no discrepancy.
    'mismatch' rows contain q=0,2,3 with the same fixed xi.
    Results refer to ONE white-noise realization, not Monte Carlo means.
    """
    if sigmas is None:
        sigmas = 10.0**(-np.arange(2, 9, dtype=float))
    sigmas = tuple(float(s) for s in sigmas)
    qs = tuple(float(q) for q in qs)
    M = int(M)
    if M < 1 or not sigmas or any(s <= 0 or not np.isfinite(s) for s in sigmas):
        raise ValueError('Require M>=1 and positive finite noise levels')
    if len(set(qs)) != len(qs) or any(not np.isfinite(q) for q in qs):
        raise ValueError('qs must be distinct finite values')
    if 0.0 not in qs or 2.0 not in qs or 3.0 not in qs:
        raise ValueError('Use qs containing 0, 2, 3 to make all five figures')
    if not np.isfinite(beta) or beta == 0:
        raise ValueError('Boundary mismatch beta must be finite and nonzero')

    # Generate a single fixed finite-dimensional Gaussian realization.
    rng = np.random.default_rng(noise_seed)
    z = rng.standard_normal(M*M)

    # Only once: project the continuous true source and build the spectrum.
    base = construct_problem(M, 1.0, truth, beta=beta, mode='mismatch',
                             noise_std=z, ref_M=ref_M,
                             norm_order=norm_order)
    s = base['svals']
    x = base['x_true']
    e2 = float(base['proj_err2'])
    xi = base['xi_phys']
    b_full = base['b_clean']
    b_miss = b_full+xi

    # Confirm physical model setup and exact projection of boundary discrepancy.
    np.testing.assert_allclose(xi, obs(M, beta), atol=0, rtol=0)
    np.testing.assert_allclose(base['xi_disc'], np.zeros_like(xi), atol=0, rtol=0)
    np.testing.assert_allclose(b_full, s*x, rtol=1e-14, atol=1e-14)

    # p=1: alpha=1, deterministic small-noise limit m_1 on the fixed grid.
    reg_lim = response(s, b_miss, sigma=1.0, lam=1.0)
    proj = np.sqrt(e2)
    print(f'Poisson: M={M}, M^2={M*M:,}, beta={beta:g}', flush=True)
    print(f'||xi_M||={np.linalg.norm(xi):.6e}, '
          f'||P_M f*||={np.linalg.norm(x):.6e}, '
          f'projection residual={proj:.4e}', flush=True)

    rows = []
    for sigma in sigmas:
        # Same standard noise coordinates and deterministic data at each sigma.
        noise = sigma*z
        p0_amp = None
        for q in qs:
            lam = lam_rule(sigma, q)
            prob = dict(base, sigma=sigma, noise=noise,
                        b=b_miss+noise, xi_phys=xi, mode='mismatch')
            post = compute_posterior(prob, lam)
            mu = post['mean']
            trQ = post['cov_trace']
            err = float(np.sqrt(np.dot(mu-x,mu-x)+e2))
            d = response(s, xi, sigma, lam)
            amp = float(np.linalg.norm(d))
            rows.append(dict(
                sigma=sigma, q=q, p=q/2.0, case='mismatch',
                M=M, n=M*M, beta=beta, lam=lam, alpha=post['alpha'],
                mean_norm=float(np.linalg.norm(mu)), err_H=err,
                w2_truth=w2_dirac(post, x, e2),
                w2_reg=float(np.sqrt(np.linalg.norm(mu-reg_lim)**2+trQ)),
                w2_zero=float(np.sqrt(np.dot(mu,mu)+trQ)),
                trQ=float(trQ), phys_amp=amp, xi_norm=float(np.linalg.norm(xi)),
                disc_amp=0.0, proj_err=proj,
            ))

            if q == 0.0:
                p0_amp = amp
                # Test the exact, independently derived Poisson amplitude formula.
                np.testing.assert_allclose(amp, exact_amp(sigma, beta, M),
                                           rtol=2e-12, atol=1e-12)

            print(f'sigma={sigma:.0e}, p={q/2:g}, wrong boundary: '
                  f'||mu||={np.linalg.norm(mu):.5e}, '
                  f'err={err:.5e}, amp={amp:.5e}', flush=True)

        # Complete observations are a no-discrepancy p=0 BASELINE, not a
        # second constructed discrepancy. Use exactly the SAME noise sample.
        if compare_full:
            lam = 1.0
            good_prob = dict(base, sigma=sigma, noise=noise,
                             b=b_full+noise,
                             xi_phys=np.zeros_like(xi), mode='full')
            good_post = compute_posterior(good_prob, lam)
            mu0 = good_post['mean']
            trQ = good_post['cov_trace']
            err = float(np.sqrt(np.dot(mu0-x,mu0-x)+e2))
            rows.append(dict(
                sigma=sigma, q=0.0, p=0.0, case='full',
                M=M, n=M*M, beta=beta, lam=lam, alpha=good_post['alpha'],
                mean_norm=float(np.linalg.norm(mu0)), err_H=err,
                w2_truth=w2_dirac(good_post, x, e2),
                w2_reg=np.nan, w2_zero=np.nan, trQ=float(trQ),
                phys_amp=0.0, xi_norm=0.0, disc_amp=0.0, proj_err=proj,
            ))
            # The two means differ ONLY by the deterministic response.
            d0 = response(s, xi, sigma, 1.0)
            np.testing.assert_allclose(
                np.linalg.norm(d0), p0_amp,
                rtol=5e-13, atol=1e-12)
            # Verify coefficient-wise for the same sigma, without extra solve.
            filt = s**3/(s**4+sigma**2)
            np.testing.assert_allclose(
                filt*(b_miss+noise)-mu0, d0,
                rtol=1e-10, atol=1e-10)
    return rows


def plot(rows):
    """Five publication-style figures; decreasing sigma runs left-to-right."""
    if not rows:
        raise ValueError('No results to plot')
    figs = []

    def grab(case, q):
        return sorted(
            [r for r in rows if r['case']==case and r['q']==q],
            key=lambda r:r['sigma'], reverse=True)

    def curve(ax, rr, key, label, color, marker):
        if not rr:
            raise ValueError(f'Empty curve: {label}; check qs and compare_full')
        x = [r['sigma'] for r in rr]
        y = [r[key] for r in rr]
        ax.loglog(x, y, '-', marker=marker, color=color,
                  linewidth=LINE_WIDTH, markersize=MARKER_SIZE, label=label)

    def finish(ax, title, ylabel, loc='best', anchor=None):
        ax.set_title(title, fontsize=TITLE_SIZE)
        ax.set_xlabel(r'$\sigma$', fontsize=LABEL_SIZE)
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
        ax.invert_xaxis()
        ax.grid(True, which='both', alpha=.15)
        opts = dict(loc=loc, fontsize=LEGEND_SIZE)
        if anchor is not None:
            opts['bbox_to_anchor'] = anchor
        ax.legend(**opts)
        ax.figure.tight_layout()
        figs.append(ax.figure)

    # Figure 1: posterior mean norms with correct and misspecified boundary.
    fig, ax = plt.subplots(figsize=(5,4))
    curve(ax, grab('full',0.), 'mean_norm', 'correct boundary',
          'tab:blue', 'o')
    curve(ax, grab('mismatch',0.), 'mean_norm', 'wrong boundary',
          'tab:orange', 'D')
    rr = grab('mismatch',0.)
    sig = np.array([r['sigma'] for r in rr])
    val = np.array([r['mean_norm'] for r in rr])
    # ref = val[0]*(sig/sig[-1])**(-1/2)
    ref = val[0]*(sig/sig[0])**(-1/2)
    ax.loglog(sig, ref, '--', color='black', linewidth=1.5,
              label=r'reference: $\sigma^{-1/2}$')
    finish(ax, r'Posterior mean norm: $\lambda_{\sigma}=\sigma^{2p}, p=0$',
           r'$\|\mu_1\|_{\mathcal X}$')

    # Figure 2: three posterior convergence regimes (two different targets).
    fig, ax = plt.subplots(figsize=(5,4))
    curve(ax, grab('full',0.), 'w2_truth',
          r'$p=0:\ W_2(\pi_1,\delta_{f^*})$', 'tab:green', 'v')
    curve(ax, grab('mismatch',2.), 'w2_reg',
          r'$p=1:\ W_2(\pi_1,\delta_{m_{\alpha_*}})$', 'tab:blue', 'o')
    curve(ax, grab('mismatch',3.), 'w2_zero',
          r'$p=\frac{3}{2}:\ W_2(\pi_1,\delta_0)$', 'tab:red', 'D')
    finish(ax, 'Posterior convergence', r'$W_2$', loc='best')

    # Figure 3: reconstruction error with/without boundary mismatch at p=0.
    fig, ax = plt.subplots(figsize=(5,4))
    curve(ax, grab('full',0.), 'err_H', 'correct boundary',
          '#2A9D8F', '>')
    curve(ax, grab('mismatch',0.), 'err_H', 'wrong boundary',
          'deeppink', 'D')
    rr = grab('mismatch',0.)
    sig = np.array([r['sigma'] for r in rr])
    val = np.array([r['err_H'] for r in rr])
    ref = val[0]*(sig/sig[0])**(-1/2)
    ax.loglog(sig,ref,'k--',linewidth=1.5,
              label=r'reference: $\sigma^{-1/2}$')
    finish(ax, r'Reconstruction error: $\lambda_{\sigma}=\sigma^{2p}, p=0$',
           r'$\|\mu_1-f^*\|_{\mathcal X}$')

    # Figure 4: errors at p=1 and 3/2, both with the boundary discrepancy.
    fig, ax = plt.subplots(figsize=(5,4))
    curve(ax, grab('mismatch',2.), 'err_H', r'$p=1$',
          'tab:blue', 'o')
    curve(ax, grab('mismatch',3.), 'err_H', r'$p=\frac{3}{2}$',
          'tab:red', 'D')
    finish(ax, 'Reconstruction error',
           r'$\|\mu_1-f^*\|_{\mathcal X}$',
           loc='lower left', anchor=(0.006,0.04))

    # Figure 5: boundary model discrepancy response and both reference rates.
    fig, ax = plt.subplots(figsize=(5,4))
    rr = grab('mismatch',0.)
    sig = np.array([r['sigma'] for r in rr])
    amp = np.array([r['phys_amp'] for r in rr])
    curve(ax, rr, 'phys_amp', r'$\|d_{\alpha}\|_{\mathcal X}$',
          'tab:red', 'D')
    # The -3/8 reference is normalized in the small-noise regime.
    # The -1/2 line is an order-of-growth reference (not a sharp bound).
    ref_general = amp[0]*(sig/sig[0])**(-1/2)
    ax.loglog(sig,ref_general,'--',color='black',linewidth=1.5,
              label=r'reference: $\sigma^{-1/2}$')
    finish(ax, 'Discrepancy amplification',
           r'$\|d_{\sigma}\|_{\mathcal X}$')

    return figs


def save(rows, path='small_noise_poisson.csv'):
    """Export numerical results for paper figures and diagnostics."""
    if not rows:
        raise ValueError('No data rows to export')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_rate(rows, last=5):
    """Fit log(||d_sigma||) vs log(sigma) at the smallest noise values."""
    rr = sorted([r for r in rows if r['case']=='mismatch' and r['q']==0.],
                key=lambda r:r['sigma'])[:last]
    if len(rr) < 2:
        return float('nan')
    slope = float(np.polyfit(np.log([r['sigma'] for r in rr]),
                             np.log([r['phys_amp'] for r in rr]), 1)[0])
    print(f'Asymptotic fitted slope ({len(rr)} smallest sigma): {slope:.6f}')
    print('Theoretical slope: -0.375000 (= -3/8)')
    return slope


##-------------- main function ---------------------
if __name__ == '__main__':
    sigmas = 10.0**(-np.arange(2, 9, dtype=float))
    M = 1024             # M modes PER axis; total parameter dim = M*M.
    beta = 0.1         # True u(1,y)=beta*sin(pi*y); working BC is zero.

    rows = run(sigmas=sigmas, M=M, beta=beta,
               qs=(0., 2., 3.), noise_seed=2026,
               compare_full=True)
    print_rate(rows, last=5)

    out = Path(__file__).resolve().parent / 'small_noise_figs'
    out.mkdir(parents=True, exist_ok=True)
    save(rows, out/'small_noise_poisson.csv')
    figs = plot(rows)
    names = [
        'mean_norm_poisson',
        'w2_convergence_poisson',
        'reconstruction_p0_poisson',
        'reconstruction_p1_p15_poisson',
        'discrepancy_amplification_poisson',
    ]
    for fig, name in zip(figs, names):
        fig.savefig(out/f'{name}.pdf', bbox_inches='tight')
        fig.savefig(out/f'{name}.png', dpi=200, bbox_inches='tight')
    print(f'All results written to {out}')
    plt.show()

# %%
