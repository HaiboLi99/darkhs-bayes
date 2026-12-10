# %%
"""Empirical-Bayes reconstruction test for the nonlocal diffusion example.
Select mode='full' for correctly specified observations, or mode='zero'
with missing='max' (or an integer) for the partial-observation mismatch.
The latter still uses the full working forward matrix and the same iid noise.
"""

import numpy as np
import matplotlib.pyplot as plt

from nonlocal_prob import construct_problem, probes, truth, values
from bayes_post import compute_posterior, w2_dirac
from eb import EBLikelihood, estimate_lambda

plt.rcParams['text.usetex'] = True
TITLE_SIZE = 15
LABEL_SIZE = 14
LEGEND_SIZE = 12


def check_evidence(seed=10):
    """Compare the SVD log evidence against a direct finite Gaussian density."""
    par = probes(N=2, seed=seed)
    pr = construct_problem(6, 5, 0.2, truth, probe_set=par,
                           noise_seed=seed+1)
    lam = 0.7
    A, b, sigma = pr['A'], pr['b'], pr['sigma']
    calc = EBLikelihood(pr)
    ell_svd = calc.loglike_lambda(lam)
    C0 = lam * (A.T @ A)
    S = A @ C0 @ A.T + sigma**2 * np.eye(A.shape[0])
    sign, logdet = np.linalg.slogdet(S)
    assert sign > 0
    ell_direct = -0.5*(logdet - A.shape[0]*np.log(sigma**2)) + \
                 0.5*(np.dot(b,b)/sigma**2 - np.dot(b,np.linalg.solve(S,b)))
    np.testing.assert_allclose(ell_svd, ell_direct, rtol=2e-10, atol=2e-10)
    print(f'Evidence check, SVD vs Gaussian density: {abs(ell_svd-ell_direct):.2e}')


def run(n=3000, J=200, N=30, sigma=1e-4,
        seed=121119, noise_seed=3702,
        mode='full', missing=None,
        lambda_bounds=(1e-12, 1e6), grid_size=181):
    """Construct one observed dataset, estimate lambda, compute EB posterior."""
    par = probes(N=N, seed=seed)
    sig = sigma
    pr = construct_problem(n, J, sigma, truth, probe_set=par,
                           noise_seed=noise_seed, mode=mode, missing=missing)
    svd = np.linalg.svd(pr['A'], full_matrices=False)
    eb = estimate_lambda(pr, svd=svd, lambda_bounds=lambda_bounds,
                         grid_size=grid_size)
    post = compute_posterior(pr, eb['lam_hat'], svd=svd)
    # Reference lambda=1 posterior is a diagnostic, not part of EB.
    post_fixed = compute_posterior(pr, 1.0, svd=svd)

    def diagnostics(po):
        err2 = np.linalg.norm(po['mean']-pr['x_true'])**2 + pr['proj_err2']
        return (float(np.sqrt(err2)),
                w2_dirac(po, pr['x_true'], pr['proj_err2']))

    err_eb, w2_eb = diagnostics(post)
    err_fixed, w2_fixed = diagnostics(post_fixed)
    print(f'n={n}, J={J}, N={N}, sigma={sigma:g}, mode={mode}, missing={pr["missing"]}')
    print(f'EB: lambda={eb["lam_hat"]:.6g}, alpha={eb["alpha_hat"]:.6g}, '
          f'ell={eb["loglik"]:.6g}, maximizer={eb["boundary"]}')
    print(f'EB posterior:    error={err_eb:.5g}, W2={w2_eb:.5g}')
    print(f'Fixed lambda=1: error={err_fixed:.5g}, W2={w2_fixed:.5g}')
    print(f'Prior basis size: {n}; usable positive singular values: {eb["rank"]}')
    if eb['boundary'] != 'interior':
        print('Warning: EB optimum is on the search boundary. Consider '
              'checking wider bounds and the evidence profile.')
    return sig, pr, post, post_fixed, eb


def plot_evidence(eb):
    """Evidence relative to the maximum; finite samples may have several peaks."""
    fig, ax = plt.subplots(figsize=(5,4))
    x = eb['grid_alpha']
    y = eb['grid_loglik'] - eb['loglik']
    ax.semilogx(x, y, color='tab:purple', lw=1.6, label='log evidence')
    ax.axvline(eb['alpha_hat'], color='tab:red', ls='--', lw=1.5,
               label=r'EB: $\widehat\alpha$')
    ax.set(xlabel=r'$\alpha$', ylabel=r'$\ell_h(\alpha)-\ell_h(\widehat\alpha)$')
    ax.set_title('Empirical Bayes evidence', fontsize=TITLE_SIZE)
    ax.set_xlabel(r'$\alpha$', fontsize=LABEL_SIZE)
    ax.set_ylabel(r'$\ell_h(\alpha)-\ell_h(\widehat\alpha)$', fontsize=LABEL_SIZE)
    ax.grid(True, which='both', alpha=0.15)
    ax.legend(fontsize=LEGEND_SIZE)
    fig.tight_layout()
    return fig


def plot_recon(sigma, pr, post, post_fixed):
    """Plot kernel reconstruction with legend below the axes."""
    s = pr['s']
    w = pr['w']
    mean = values(post['mean'], w)
    exp=int(round(-np.log10(sigma)))
    sd = values(np.sqrt(np.maximum(post['cov_diag'], 0.0)), w)
    mean_fixed = values(post_fixed['mean'], w)
    dense_s = np.linspace(0, 1, 1400)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(dense_s, truth(dense_s), 'k--', lw=1.8,
            label='true kernel', zorder=3)
    ax.plot(s, mean_fixed, color='tab:blue', ls=':', lw=1.5,
            label=r'posterior mean ($\lambda=1$)', zorder=2)
    ax.plot(s, mean, color='tab:orange', lw=1.5,
            label='EB posterior mean', zorder=2)
    ax.fill_between(
        s, mean - 2*sd, mean + 2*sd,
        color='tab:orange', alpha=0.18,
        label=r'EB: $\pm 2$ marginal std',
        zorder=1
    )
    ax.set_title(rf'Reconstruction: $\sigma=10^{{-{exp}}}$',
                 fontsize=TITLE_SIZE)
    ax.set_xlabel(r'$s$', fontsize=LABEL_SIZE)
    ax.set_ylabel(r'$f(s)$', fontsize=LABEL_SIZE)
    ax.set_xlim(0., 1.)
    ax.grid(True, alpha=.1)
    # Place the legend outside, below the axes.
    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        fontsize=10,
        frameon=False
    )
    # Reserve space below the axes for the legend.
    fig.subplots_adjust(bottom=0.30)

    return fig



if __name__ == '__main__':
    check_evidence()
    sigma, pr, post, post_fixed, eb = run()
    fig = plot_evidence(eb)
    fig.savefig('eb_evidence.pdf', bbox_inches='tight')
    fig.savefig('eb_evidence.png', dpi=200, bbox_inches='tight')
    fig = plot_recon(sigma, pr, post, post_fixed)
    fig.savefig('eb_recons.pdf', bbox_inches='tight')
    fig.savefig('eb_recons.png', dpi=200, bbox_inches='tight')
    plt.show()
# %%
