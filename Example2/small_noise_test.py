# %%
"""Small-noise experiment: one missing output channel in nonlocal diffusion.

Continuous model:
    (Tf)_k(x) = int_0^1 f(s) [u_k(x+s)+u_k(x-s)-2u_k(x)] ds.

One selected channel has its *signal* replaced by zero, but its iid
Gaussian white-noise coefficients are retained. The working likelihood still
uses the complete forward matrix A. Hence the deterministic discrepancy
xi = - (noiseless output in the selected channel) is fixed across sigma.

This is deliberately misspecified partial-observation inference, NOT the
correctly modeled case in which the channel is removed from A and the data.

Code parameter q: lam_sigma = sigma**q, alpha_sigma = sigma**(2-q).
Manuscript parameter p: lam_sigma = sigma**(2p), so q=0,2,3 correspond to
p=0,1,3/2. The probe realization, A, missing channel, and Gaussian noise
realization are held fixed as sigma decreases.

Uses existing nonlocal_prob.py and bayes_post.py unchanged.
"""

import csv
import numpy as np
import matplotlib.pyplot as plt

from nonlocal_prob import construct_problem, probes, truth
from bayes_post import compute_posterior, response, w2_dirac

# Match the earlier Fredholm figures.
plt.rcParams['text.usetex'] = True
TITLE_SIZE = 15
LABEL_SIZE = 14
LEGEND_SIZE = 12
MARKER_SIZE = 4
LINE_WIDTH = 1.5


def lam_rule(sigma, q=0.):
    """Use q=2*p, where p is the manuscript regularization exponent."""
    return sigma**q


def run(sigmas=None, n=1000, J=100, N=30, missing='max',
        qs=(0., 2., 3.), seed=121119, noise_seed=3702,
        op_order=3, data_cells=64, data_order=8,
        compare_full=True):
    """Return numerical results for the fixed missing-channel model.

    Parameters
    ----------
    missing : 0-based integer or 'max'
        Index of the probe whose output signal is set to zero. 'max' selects
        the probe with the largest noiseless output norm (once only).
    compare_full : bool
        Also compute the no-discrepancy reconstruction for q=0 as a baseline.
        This is NOT a second choice of model discrepancy.

    Output fields include mean_norm, err_H, w2_truth, w2_reg, w2_zero,
    phys_amp, disc_amp, xi_norm, trQ. 'full' comparison rows contain q=0 only.
    """
    if sigmas is None:
        sigmas = 10.0**(-np.arange(2, 9, dtype=float))
    sigmas = [float(s) for s in sigmas]
    qs = tuple(float(q) for q in qs)
    if not sigmas or any(not np.isfinite(s) or s <= 0 for s in sigmas):
        raise ValueError('All noise levels must be positive and finite')
    if any(not np.isfinite(q) for q in qs) or len(set(qs)) != len(qs):
        raise ValueError('qs must be distinct finite exponents')
    if 0. not in qs:
        raise ValueError('Include q=0 to test the vanishing-regularization case')

    # Probe functions and the observation noise are fixed for all sigma.
    par = probes(N=N, seed=seed)
    z = np.random.default_rng(noise_seed).standard_normal(N*J)

    # Assemble the physical data only once. mode='zero' changes the signal,
    # NOT the Gaussian noise, retaining the correct iid covariance sigma^2 I.
    base = construct_problem(
        n, J, 1.0, truth, probe_set=par, noise_std=z,
        mode='zero', missing=missing, op_order=op_order,
        data_cells=data_cells, data_order=data_order,
    )
    miss = int(base['missing'])
    part = slice(miss*J, (miss+1)*J)
    if np.linalg.norm(base['xi_phys'][part]) == 0:
        raise ValueError('Selected probe has zero noiseless response')
    expected = np.zeros(N*J)
    expected[part] = -base['b_clean'][part]
    np.testing.assert_allclose(base['xi_phys'], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(base['b_clean']-base['A']@base['x_true'],
                               base['xi_disc'], rtol=1e-10, atol=1e-12)

    print(f'Nonlocal: N={N}, J={J}, n={n}, m={N*J}', flush=True)
    print(f'Missing probe = {miss} (zero-based; #{miss+1} in a paper)', flush=True)
    print(f'||xi||={np.linalg.norm(base["xi_phys"]):.5e}; '
          f'||xi_disc||={np.linalg.norm(base["xi_disc"]):.5e}', flush=True)
    print('Computing SVD of the fixed forward matrix...', flush=True)
    svd = np.linalg.svd(base['A'], full_matrices=False)
    print('SVD finished.', flush=True)

    xi = base['xi_phys']
    x = base['x_true']
    e2 = float(base['proj_err2'])
    b_miss = base['b_clean'] + xi
    b_full = base['b_clean']

    # q=2 --> alpha=1; use exactly the same misspecified data but sigma=0.
    reg_lim = response(svd, b_miss, sigma=1.0, lam=1.0)

    rows = []
    for sigma in sigmas:
        print(f'\nsigma={sigma:.0e}', flush=True)
        for q in qs:
            lam = lam_rule(sigma, q)
            pr = dict(base, sigma=sigma, xi_phys=xi,
                      noise=sigma*z, b=b_miss+sigma*z)
            post = compute_posterior(pr, lam, svd=svd)
            mu = post['mean']
            trQ = post['cov_trace']
            err_H = float(np.sqrt(np.linalg.norm(mu-x)**2+e2))
            d = float(np.linalg.norm(response(svd, xi, sigma, lam)))
            d_disc = float(np.linalg.norm(
                response(svd, base['xi_disc'], sigma, lam)))
            row = dict(
                sigma=sigma, q=q, p=q/2., case='missing',
                n=n, J=J, N=N, missing=miss, lam=lam, alpha=post['alpha'],
                mean_norm=float(np.linalg.norm(mu)), err_H=err_H,
                w2_truth=w2_dirac(post, x, e2),
                w2_reg=float(np.sqrt(np.linalg.norm(mu-reg_lim)**2+trQ)),
                w2_zero=float(np.sqrt(np.dot(mu, mu)+trQ)),
                trQ=float(trQ), miss_amp=d, phys_amp=d, disc_amp=d_disc,
                xi_norm=float(np.linalg.norm(xi)),
                xi_disc=float(np.linalg.norm(base['xi_disc'])),
                proj_err=float(np.sqrt(e2)),
            )
            rows.append(row)
            print(f'  p={q/2:g}: ||mu||={row["mean_norm"]:.4e}, '
                  f'error={err_H:.4e}, response={d:.4e}', flush=True)

        # Full observations only as a q=0 baseline, without extra discrepancy.
        if compare_full:
            pr = dict(base, sigma=sigma, xi_phys=np.zeros(N*J),
                      noise=sigma*z, b=b_full+sigma*z, mode='full')
            post = compute_posterior(pr, lam_rule(sigma, 0.), svd=svd)
            mu = post['mean']
            rows.append(dict(
                sigma=sigma, q=0., p=0., case='full', n=n, J=J, N=N,
                missing=miss, lam=1., alpha=post['alpha'],
                mean_norm=float(np.linalg.norm(mu)),
                err_H=float(np.sqrt(np.linalg.norm(mu-x)**2+e2)),
                w2_truth=w2_dirac(post, x, e2), w2_reg=np.nan,
                w2_zero=np.nan, trQ=float(post['cov_trace']),
                miss_amp=0., phys_amp=0., disc_amp=float(np.linalg.norm(
                    response(svd, base['xi_disc'], sigma, 1.))),
                xi_norm=0.,
                xi_disc=float(np.linalg.norm(base['xi_disc'])),
                proj_err=float(np.sqrt(e2)),
            ))

    return rows


def plot(rows):
    """Four publication-style figures; sigma decreases from left to right."""
    if not rows:
        raise ValueError('No rows to plot')

    def grab(case, q):
        return sorted((r for r in rows if r['case'] == case and r['q'] == q),
                      key=lambda r: r['sigma'], reverse=True)

    figs = []
    labels = {
        'full': 'complete observation',
        'missing': 'partial observation',
    }
    colors0 = {'full': '#2A9D8F', 'missing': 'deeppink'}
    marks0 = {'full': '>', 'missing': 'D'}
    colors1 = {'full': 'tab:blue', 'missing': 'tab:orange'}
    marks = {'full': 'o', 'missing': 'D'}

    def curve(ax, rr, key, label, color, marker):
        if rr:
            ax.loglog([r['sigma'] for r in rr], [r[key] for r in rr],
                      linestyle='-', marker=marker, markersize=MARKER_SIZE,
                      color=color, linewidth=LINE_WIDTH, label=label)

    def finish(ax, title, ylabel, legend_loc='best'):
        ax.set_title(title, fontsize=TITLE_SIZE)
        ax.set_xlabel(r'$\sigma$', fontsize=LABEL_SIZE)
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
        ax.invert_xaxis()
        ax.grid(True, which='both', alpha=.15)
        ax.legend(fontsize=LEGEND_SIZE, loc=legend_loc)
        ax.figure.tight_layout()
        figs.append(ax.figure)

    # Figure 1: posterior mean norm, vanishing regularization (p=0).
    fig, ax = plt.subplots(figsize=(5, 4))
    for name in ('full', 'missing'):
        curve(ax, grab(name, 0.), 'mean_norm', labels[name],
              colors1[name], marks[name])
    rr = grab('missing', 0.)
    if rr:
        sig = np.array([r['sigma'] for r in rr])
        vals = np.array([r['mean_norm'] for r in rr])
        ref = vals[0]*(sig/sig[0])**(-0.5)
        ax.loglog(sig, ref, 'k--', linewidth=1.5,
                  label=r'reference: $\sigma^{-1/2}$')
    finish(ax, r'Posterior mean norm: $\lambda_{\sigma}=\sigma^{2p}, p=0$',
           r'$\|\mu_1\|_{\mathcal X}$')

    
    # Figure 2: posterior convergence for p=0, 1, 3/2.
    fig, ax = plt.subplots(figsize=(5, 4))
    # p=0: complete observations
    curve(
        ax, grab('full', 0.), 'w2_truth',
        r'$p=0:\ W_2(\pi_1,\delta_{f^*})$',
        'tab:green', 'v'
    )
    # p=1: one zeroed output channel
    curve(
        ax, grab('missing', 2.), 'w2_reg',
        r'$p=1:\ W_2(\pi_1,\delta_{m_{\alpha_*}})$',
        'tab:blue', 'o'
    )
    # p=3/2: one zeroed output channel
    curve(
        ax, grab('missing', 3.), 'w2_zero',
        r'$p=\frac{3}{2}:\ W_2(\pi_1,\delta_0)$',
        'tab:red', 'D'
    )
    finish(ax, 'Posterior convergence', r'$W_2$')


    # Figure 3: reconstruction error for p=0.
    fig, ax = plt.subplots(figsize=(5, 4))
    for name in ('full', 'missing'):
        curve(ax, grab(name, 0.), 'err_H', labels[name],
              colors0[name], marks0[name])
    rr = grab('missing', 0.)
    if rr:
        sig = np.array([r['sigma'] for r in rr])
        vals = np.array([r['err_H'] for r in rr])
        ref = vals[0]*(sig/sig[0])**(-0.5)
        ax.loglog(sig, ref, 'k--', linewidth=1.5,
                  label=r'reference: $\sigma^{-1/2}$')
    finish(ax, r'Reconstruction error: $\lambda_{\sigma}=\sigma^{2p}, p=0$',
           r'$\|\mu_1-f^*\|_{\mathcal X}$')

    # Figure 4: reconstruction error for fixed/increasing regularization.
    fig, ax = plt.subplots(figsize=(5, 4))
    curve(ax, grab('missing', 2.), 'err_H', r'$p=1$', 'tab:blue', 'o')
    curve(ax, grab('missing', 3.), 'err_H',
          r'$p=\frac{3}{2}$', 'tab:red', 'D')
    finish(ax, 'Reconstruction error', r'$\|\mu_1-P_{\mathcal{H}}f^*\|_{\mathcal X}$')
    ax.legend(loc='best')

    # Figure 5: model discrepancy amplification (p=0)
    fig, ax = plt.subplots(figsize=(5, 4))
    rr = grab('missing', 0.)
    sigmas = np.array([r['sigma'] for r in rr])
    vals = np.array([r['miss_amp'] for r in rr])
    ax.loglog(
        sigmas, vals,
        linestyle='-',
        marker='D',
        color='tab:red',
        markersize=4,
        linewidth=1.5,
        label=r'$\|d_{\alpha}\|_{\mathcal X}$'
    )
    # Reference growth rate: sigma^(-1/2)
    ref = vals[0] * (sigmas / sigmas[0])**(-0.5)
    ax.loglog(
        sigmas, ref, 'k--',
        linewidth=1.5,
        label=r'reference: $\sigma^{-1/2}$'
    )
    finish(ax, r'Discrepancy amplification', r'$\|d_{\alpha}\|_{\mathcal X}$')

    return figs


def save(rows, path='small_noise.csv'):
    """Save all diagnostics for later checking and figure regeneration."""
    if not rows:
        raise ValueError('No rows to save')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    sigmas = 10.0**(-np.arange(2, 9, dtype=float))

    # 0-based probe index; 'max' selects the largest noiseless output once.
    missing = 15  # e.g., set missing=15 to remove probe #16.

    rows = run(sigmas=sigmas, n=3000, J=200, N=30, missing=missing,
               qs=(0., 2., 3.), seed=121119, noise_seed=3702,
               compare_full=True)
    save(rows, 'small_noise.csv')

    figs = plot(rows)
    names = ['mean_norm', 'w2_convergence', 'reconstruction_p0',
             'reconstruction_p1_p15', 'discrepancy_amplification']
    for fig, name in zip(figs, names):
        fig.savefig(f'{name}_nonlocal.pdf', bbox_inches='tight')
        fig.savefig(f'{name}_nonlocal.png', dpi=200, bbox_inches='tight')
    plt.show()
# %%