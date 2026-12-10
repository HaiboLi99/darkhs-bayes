# %%
"""Single-observation reconstruction and checks for nonlocal kernel learning.

Uses nonlocal_prob.py and bayes_post.py without changing either module.
The state space is X=L2([0,1],rho_h), not unweighted L2; both posterior
coefficients and posterior standard deviations are converted to function
values with the weighted orthonormal piecewise-constant basis.
"""

import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['text.usetex'] = True

from nonlocal_prob import construct_problem, mat, probes, truth, values
from bayes_post import compute_posterior, w2_dirac

# Match the figures in the preceding Fredholm experiments.
TITLE_SIZE = 15
LABEL_SIZE = 14
LEGEND_SIZE = 12


def check_conditioning(seed=1234):
    """Small independent finite-dimensional Gaussian conditioning test."""
    par = probes(N=2, seed=seed)
    pr = construct_problem(10, 8, 1e-3, truth, probe_set=par,
                           noise_seed=seed + 1)
    lam = 0.8
    po = compute_posterior(pr, lam)
    A, b, sigma = pr['A'], pr['b'], pr['sigma']
    C0 = lam * (A.T @ A)
    S = A @ C0 @ A.T + sigma**2 * np.eye(A.shape[0])
    mu_ref = C0 @ A.T @ np.linalg.solve(S, b)
    cov_ref = C0 - C0 @ A.T @ np.linalg.solve(S, A @ C0)
    mean_rel = np.linalg.norm(mu_ref - po['mean']) / max(1., np.linalg.norm(mu_ref))
    cov_rel = np.linalg.norm(np.diag(cov_ref) - po['cov_diag']) / max(1., np.linalg.norm(po['cov_diag']))
    print(f'Independent Gaussian conditioning check: mean={mean_rel:.2e}, '
          f'covariance diagonal={cov_rel:.2e}')
    assert mean_rel < 1e-7 and cov_rel < 1e-7


def run(n=200, J=100, sigma=1e-4, lam=1., N=30,
        seed=121119, noise_seed=3702, mode='full', missing=None,
        op_order=3, check=True):
    """Build one continuous-data nonlocal experiment and compute its posterior.

    n: number of parameter cells in [0,1]
    J: number of observation cells *per probe* in [0,1]
    N: number of random Gaussian-bump probes (held fixed by seed)
    mode: 'full', 'zero', or 'drop' (see nonlocal_prob.construct_problem)

    Returns (problem, posterior) in exactly the style of the Fredholm test.
    """
    par = probes(N=N, seed=seed)
    pr = construct_problem(n, J, sigma, truth, probe_set=par,
                           noise_seed=noise_seed, op_order=op_order,
                           mode=mode, missing=missing)
    svd = np.linalg.svd(pr['A'], full_matrices=False)
    po = compute_posterior(pr, lam, svd=svd)
    x, mu = pr['x_true'], po['mean']
    e2 = float(pr['proj_err2'])

    # The coordinate 2-norm equals the L2(rho_h) norm.
    err = np.sqrt(np.linalg.norm(mu-x)**2 + e2)
    true_norm = np.sqrt(np.dot(x,x) + e2)
    rel_err = err / true_norm
    w2 = w2_dirac(po, x, e2)
    res = np.linalg.norm(pr['A'] @ mu - pr['b']) / max(np.linalg.norm(pr['b']), 1e-15)
    disc = np.linalg.norm(pr['xi_disc'])
    phys = np.linalg.norm(pr['xi_phys'])

    # Structural and weighting checks.
    np.testing.assert_allclose(pr['b'], pr['b_clean'] + pr['xi_phys'] + pr['noise'],
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(po['cov_diag'].sum(), po['cov_trace'], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.sum(pr['w'])*pr['ds'], 1., rtol=1e-12, atol=1e-12)
    assert np.all(po['cov_diag'] >= -1e-12)
    assert e2 >= 0 and np.all(pr['w'] > 0)
    np.testing.assert_allclose(w2**2, err**2 + po['cov_trace'], rtol=1e-11)

    # Compare independent x-quadrature orders for the Galerkin matrix.
    if check:
        A_hi = mat(n, J, par, w=pr['w'], order_x=op_order + 3)
        A_err = np.linalg.norm(pr['A']-A_hi) / np.linalg.norm(A_hi)
    else:
        A_err = float('nan')

    print(f'N={N}, J={J}, n={n}, m={pr["A"].shape[0]}, '
          f'sigma={sigma:.1e}, lam={lam:g}, mode={mode}')
    print(f'Relative mean error in L2(rho_h): {rel_err:.4e}')
    print(f'W2 to true continuous kernel:     {w2:.4e}')
    print(f'Relative observation residual:     {res:.4e}')
    print(f'Posterior covariance trace:      {po["cov_trace"]:.4e}')
    print(f'L2(rho_h) projection error:      {np.sqrt(e2):.4e}')
    print(f'Discretization discrepancy:      {disc:.4e}')
    print(f'Model discrepancy:               {phys:.4e}')
    print(f'Exploration density range:       [{pr["w"].min():.4e}, '
          f'{pr["w"].max():.4e}]')
    if check:
        print(f'Relative A quadrature difference:  {A_err:.4e}')

    return pr, po


def plot(pr, po):
    """Truth, posterior mean, and pointwise +/-2 marginal std in L2(rho_h)."""
    s = pr['s']
    w = pr['w']
    mu = values(po['mean'], w)
    std = values(np.sqrt(np.maximum(po['cov_diag'], 0.0)), w)
    dense_s = np.linspace(0., 1., 1200)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(dense_s, truth(dense_s), 'k--', lw=2, label='true kernel')
    ax.plot(s, mu, color='tab:blue', lw=1.8, label='posterior mean')
    ax.fill_between(s, mu-2*std, mu+2*std, color='tab:blue', alpha=0.20,
                    label=r'$\pm 2$ marginal std')
    ax.set_title('Nonlocal diffusion kernel reconstruction', fontsize=TITLE_SIZE)
    ax.set_xlabel(r'$s$', fontsize=LABEL_SIZE)
    ax.set_ylabel(r'$f(s)$', fontsize=LABEL_SIZE)
    ax.grid(True, alpha=0.1)
    ax.legend(fontsize=LEGEND_SIZE,loc='lower right')
    fig.tight_layout()
    return fig


def plot_explore(pr):
    """Optional check: the data-adaptive exploration density is nonuniform."""
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    ax.plot(pr['s'], pr['w'], lw=1.8, color='tab:purple')
    ax.set(xlabel=r'$s$', ylabel=r'$w_h(s)$', title='Exploration density')
    ax.grid(alpha=.2)
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    check_conditioning()
    pr, po = run()
    fig = plot(pr, po)
    fig.savefig('nonlocal_recons.pdf', bbox_inches='tight')
    fig.savefig('nonlocal_recons.png', dpi=200, bbox_inches='tight')
    # Optional: plot_explore(pr).savefig('nonlocal_explore.pdf', bbox_inches='tight')
    plt.show()
# %%