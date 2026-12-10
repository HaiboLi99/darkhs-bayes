#%%

"""Single-observation reconstruction and checks."""
import numpy as np
import matplotlib.pyplot as plt

from fred_prob import construct_problem, mat, truth
from bayes_post import compute_posterior, w2_dirac


def run(n=800, m=1600, sigma=1e-3, lam=1.0, seed=1234):
    pr = construct_problem(n, m, sigma, truth, seed=seed)
    po = compute_posterior(pr, lam)
    x, mu = pr['x_true'], po['mean']

    # The L2 norm is Euclidean in the orthonormal cell-indicator basis.
    rel_err = np.linalg.norm(mu-x)/np.linalg.norm(x)
    w2 = w2_dirac(po, x, pr['proj_err2'])
    res = np.linalg.norm(pr['A']@mu-pr['b'])/np.linalg.norm(pr['b'])
    disc = np.linalg.norm(pr['xi_disc'])

    # Structural checks 
    np.testing.assert_allclose(pr['b'], pr['b_clean']+pr['noise']+pr['xi_phys'])
    np.testing.assert_allclose(po['cov_diag'].sum(), po['cov_trace'], rtol=1e-11)
    assert np.all(po['cov_diag'] >= -1e-13)

    # Compare two quadrature orders for A on this mesh.
    A_hi = mat(n, m, order=24)
    A_err = np.linalg.norm(pr['A']-A_hi)/np.linalg.norm(A_hi)
    print(f'n={n}, m={m}, sigma={sigma:.1e}, lam={lam:g}')
    print(f'Relative mean error: {rel_err:.4e}')
    print(f'W2 to continuous truth: {w2:.4e}')
    print(f'Relative residual: {res:.4e}')
    print(f'Covariance trace: {po["cov_trace"]:.4e}')
    print(f'L2 projection error: {np.sqrt(pr["proj_err2"]):.4e}')
    print(f'Discretization discrepancy: {disc:.4e}')
    print(f'Relative A quadrature difference (16 vs 24): {A_err:.4e}')

    # Independent finite-dimensional Gaussian conditioning check.
    if m <= 200:
        C0 = lam*(pr['A'].T @ pr['A'])
        S = pr['A'] @ C0 @ pr['A'].T + sigma**2*np.eye(m)
        mu_ref = C0 @ pr['A'].T @ np.linalg.solve(S,pr['b'])
        check = np.linalg.norm(mu_ref-mu)/max(1.0,np.linalg.norm(mu))
        print(f'Independent Gaussian conditioning check: {check:.3e}')
        assert check < 1e-7
    return pr, po


def plot(pr, po):
    s, ds = pr['s'], pr['ds']
    mu = po['mean']/np.sqrt(ds)
    std = np.sqrt(np.maximum(po['cov_diag'],0)/ds)
    fig, ax = plt.subplots(figsize=(6,4))
    ax.plot(s, truth(s), 'k--', lw=2, label='True function')
    ax.plot(s, mu, lw=1.8, label='Posterior mean')
    ax.fill_between(s, mu-2*std, mu+2*std, alpha=0.2,
                    label='$\\pm 2$ marginal std')
    ax.set(xlabel='s', ylabel='f(s)', title='Fredholm reconstruction')
    ax.grid(alpha=0.1); ax.legend(); fig.tight_layout()
    return fig


if __name__ == '__main__':
    pr, po = run()
    plot(pr, po)
    plt.show()
# %%
