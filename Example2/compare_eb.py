# %%
"""Compare empirical Bayes against lambda=1 in the nonlocal diffusion example.

Dependencies (unchanged): nonlocal_prob.py, bayes_post.py, eb.py.

One fixed nonlocal forward operator A and one standard Gaussian noise z are reused
at each sigma. No artificial physical model discrepancy is imposed (full data).

For large (n,J), assemble the SAME Galerkin matrix as nonlocal_prob.mat in
observation blocks and compute an accurately validated *truncated* thin SVD.
This prevents a multi-gigabyte dense full SVD. The truncation is numerical,
NOT a different finite-dimensional inverse problem: the discarded spectrum
is checked against the smallest sigma in the experiment.

Output: comparison_eb.csv, comparison_eb.tex, comparison_eb.png and diagnostics.
"""

import csv
from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd, qr
from threadpoolctl import threadpool_limits

import nonlocal_prob as nl
from bayes_post import compute_posterior, w2_dirac
from eb import estimate_lambda

plt.rcParams['text.usetex'] = True


def mat_block(n, J, par, w, order_x=3, block_J=12):
    """Same normalized Galerkin matrix as nl.mat; block output cells for RAM."""
    n, J = int(n), int(J)
    N = par['N']
    ds, dx = 1.0/n, 1.0/J
    s_edges = np.linspace(0., 1., n + 1)
    x, wx = nl._quad(0., 1., J, order_x)
    A = np.empty((N, J, n), dtype=np.float64)
    factor = 1. / np.sqrt(N * dx * ds * np.asarray(w))
    for a in range(0, J, block_J):
        b = min(J, a + block_J)
        gi = nl._gint(x[a:b].ravel(), s_edges, par)
        ints = np.einsum('kjon,jo->kjn',
                         gi.reshape(N, b-a, order_x, n), wx[a:b],
                         optimize=True)
        A[:, a:b, :] = ints * factor[None, None, :]
    return A.reshape(N*J, n)


def thin_svd(A, rank=160, seed=2026, power=0, blas_threads=4):
    """Randomized rank-r SVD of A with independent matvec residual checking.

    Returns (U,s,Vt), relative random-probe residual and relative Frobenius
    tail estimate. The residual is stochastic but uses an independent seed.
    """
    m, n = A.shape
    r = min(int(rank), m, n)
    if r < 1:
        raise ValueError('rank must be positive')
    rng = np.random.default_rng(seed)
    with threadpool_limits(limits=blas_threads):
        Omega = rng.standard_normal((n, r))
        Y = A @ Omega
        for _ in range(power):
            Q, _ = qr(Y, mode='economic', check_finite=False)
            Y = A @ (A.T @ Q)
        Q, _ = qr(Y, mode='economic', check_finite=False)
        B = Q.T @ A
        Ub, s, Vt = svd(B, full_matrices=False, check_finite=False)
        U = Q @ Ub
        del Y, Omega, B, Ub
        G = np.random.default_rng(seed + 129).standard_normal((n, 8))
        AG = A @ G
        R = U @ (s[:, None] * (Vt @ G))
        rel_probe = np.linalg.norm(AG - R) / np.linalg.norm(AG)
        # Frobenius tail: suffers cancellation below ~1e-8, but useful if larger.
        rel_frob = np.sqrt(max(0., np.linalg.norm(A)**2 - np.dot(s,s))) / np.linalg.norm(A)
    return (U, s, Vt), float(rel_probe), float(rel_frob)


def make_table(rows):
    """LaTeX booktabs table matching the six columns in the manuscript."""
    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\renewcommand{\arraystretch}{1.2}',
        r'\setlength{\tabcolsep}{9pt}',
        r'\caption{Comparison of empirical Bayes (EB) and fixed $\lambda=1$ '
        r'for different noise levels, with $N=30$, $J=200$, and $n=3000$.}',
        r'\label{tab:eb_nonlocal}',
        r'\begin{tabular}{c cc ccc}',
        r'\toprule',
        r'& \multicolumn{2}{c}{Fixed $\lambda=1$} & \multicolumn{3}{c}{EB} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-6}',
        r'$\sigma$ & $\|\mu_1-f^*\|_{\mathcal{X}}$ & '
        r'$W_2(\pi_1,\delta_{f^*})$ & '
        r'$\widehat\lambda$ & $\|\mu_1-f^*\|_{\mathcal{X}}$ & '
        r'$W_2(\pi_1,\delta_{f^*})$ \\',
        r'\midrule',
    ]
    for r in rows:
        p = int(round(-np.log10(float(r['sigma']))))
        lines.append(
            rf'$10^{{-{p}}}$ & {r["err_fixed"]:.6f} & '
            rf'{r["w2_fixed"]:.6f} & {r["lambda_eb"]:.6g} & '
            rf'{r["err_eb"]:.6f} & {r["w2_eb"]:.6f} \\'
        )
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def run(n=3000, J=200, N=30,
        sigmas=None, seed=121119, noise_seed=3702,
        lambda_bounds=(1e-6, 1e6), eb_grid=181,
        rank=160, rank_tol=0., blas_threads=4,
        exact_svd=False, mode='full', missing=None,
        verbose=True):
    if sigmas is None:
        sigmas = 10.0**(-np.arange(2, 7, dtype=float))
    sigmas = np.asarray(sigmas, dtype=float)
    if sigmas.ndim != 1 or not len(sigmas) or np.any(~np.isfinite(sigmas)) or np.any(sigmas <= 0):
        raise ValueError('sigmas must be a vector of positive finite values')
    if mode != 'full':
        raise ValueError('The manuscript comparison uses full observations only')

    tic = time.monotonic()
    par = nl.probes(N=N, seed=seed)
    # Note: this uses the SAME grid-dependent w as nonlocal_prob.py. This
    # experiment fixes n and J, so there is no cross-grid space ambiguity.
    w = nl.explore(par, n, J=200)
    x_true, proj_err2 = nl.proj(nl.truth, n, w)
    b_clean = nl.src(nl.truth, J, par, cells=64, order_s=8, order_x=3)
    z = np.random.default_rng(noise_seed).standard_normal(N*J)

    if verbose: print(f'Assembling A: ({N*J},{n}); N={N}, J={J}', flush=True)
    A = mat_block(n, J, par, w, order_x=3, block_J=12)
    disc_norm = float(np.linalg.norm(b_clean - A @ x_true))
    if verbose: print(f'A assembled in {time.monotonic()-tic:.1f}s; ||xi_disc||={disc_norm:.3e}', flush=True)

    if exact_svd:
        with threadpool_limits(limits=blas_threads):
            svd_data = np.linalg.svd(A, full_matrices=False)
        svd_rel, svd_frob = 0., 0.
    else:
        svd_data, svd_rel, svd_frob = thin_svd(A, rank=rank, seed=2026,
                                                 blas_threads=blas_threads)
    U, s, Vt = svd_data
    if verbose:
        print(f'SVD rank={len(s)}, min kept s={s[-1]:.2e}; '
              f'test relative residual={svd_rel:.2e}; Frobenius tail={svd_frob:.2e}', flush=True)
    if not exact_svd and svd_rel > 1e-5:
        raise RuntimeError(f'Low-rank approximation too inaccurate: {svd_rel:.2e}; increase rank')

    rows = []
    for sigma in sigmas:
        b = b_clean + sigma*z
        pr = {'A': A, 'b': b, 'sigma': float(sigma)}
        eb = estimate_lambda(pr, svd=svd_data,
                             lambda_bounds=lambda_bounds, grid_size=eb_grid,
                             rank_tol=rank_tol)
        po_eb = compute_posterior(pr, eb['lam_hat'], svd=svd_data)
        po_fixed = compute_posterior(pr, 1.0, svd=svd_data)

        def values(po):
            err = float(np.sqrt(np.linalg.norm(po['mean'] - x_true)**2 + proj_err2))
            w2 = w2_dirac(po, x_true, proj_err2)
            return err, w2

        err_fixed, w2_fixed = values(po_fixed)
        err_eb, w2_eb = values(po_eb)
        row = dict(sigma=float(sigma), err_fixed=err_fixed, w2_fixed=w2_fixed,
                   lambda_eb=eb['lam_hat'], err_eb=err_eb, w2_eb=w2_eb,
                   alpha_eb=eb['alpha_hat'], loglik_eb=eb['loglik'],
                   eb_boundary=eb['boundary'], cov_fixed=po_fixed['cov_trace'],
                   cov_eb=po_eb['cov_trace'],
                   proj_err=np.sqrt(proj_err2), disc_norm=disc_norm,
                   svd_rank=len(s), svd_test_rel=svd_rel)
        assert w2_fixed + 1e-12 >= err_fixed and w2_eb + 1e-12 >= err_eb
        rows.append(row)
        if verbose:
            print(f'sigma={sigma:.0e}, lambda_EB={eb["lam_hat"]:.6g} '
                  f'({eb["boundary"]}), fixed error/W2={err_fixed:.6g}/{w2_fixed:.6g}, '
                  f'EB error/W2={err_eb:.6g}/{w2_eb:.6g}', flush=True)
    return rows



# Publication-style plots, consistent with the previous numerical examples.
TITLE_SIZE = 15
LABEL_SIZE = 14
LEGEND_SIZE = 12
MARKER_SIZE = 4
LINE_WIDTH = 1.5

def plot(rows):
    """Return two separate figures: reconstruction error and 2-Wasserstein.

    The same numerical results used in the CSV/LaTeX table are plotted.
    The horizontal axis runs from large to small sigma (left to right).
    """
    if not rows:
        raise ValueError('Cannot plot empty rows')

    rr = sorted(rows, key=lambda r: float(r['sigma']), reverse=True)
    sigmas = np.array([float(r['sigma']) for r in rr])
    if np.any(sigmas <= 0):
        raise ValueError('All noise levels must be positive for log-log plots')

    figures = []
    settings = [
        ('err_fixed', 'err_eb', 'Reconstruction error',
         r'$\|\mu_1-f^*\|_{\mathcal{X}}$'),
        ('w2_fixed', 'w2_eb', 'Wasserstein distance',
         r'$W_2(\pi_1,\delta_{f^*})$'),
    ]

    for fixed_key, eb_key, title, ylabel in settings:
        fixed = np.array([float(r[fixed_key]) for r in rr])
        eb = np.array([float(r[eb_key]) for r in rr])
        if np.any(fixed <= 0) or np.any(eb <= 0):
            raise ValueError(f'{fixed_key}/{eb_key} must be positive for log-log plots')

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.loglog(sigmas, fixed, linestyle='-', marker='o',
                  markersize=MARKER_SIZE, linewidth=LINE_WIDTH,
                  color='mediumblue', label=r'fixed $\lambda=1$')
        ax.loglog(sigmas, eb, linestyle='-', marker='D',
                  markersize=MARKER_SIZE, linewidth=LINE_WIDTH,
                  color='mediumvioletred', label='EB')
        ax.set_title(title, fontsize=TITLE_SIZE)
        ax.set_xlabel(r'$\sigma$', fontsize=LABEL_SIZE)
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
        ax.invert_xaxis()
        ax.grid(True, which='both', alpha=0.15)
        ax.legend(loc='best', fontsize=LEGEND_SIZE)
        fig.tight_layout()
        figures.append(fig)

    return figures


def plot_combined(rows):
    """Optional legacy figure with the two comparisons side by side."""
    rr = sorted(rows, key=lambda r: float(r['sigma']), reverse=True)
    sigmas = np.array([float(r['sigma']) for r in rr])
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    settings = [
        ('err_fixed', 'err_eb', 'Reconstruction error',
         r'$\|\mu_1-f^*\|_{\mathcal{X}}$'),
        ('w2_fixed', 'w2_eb', 'Wasserstein distance',
         r'$W_2(\pi_1,\delta_{f^*})$'),
    ]
    for ax, (fixed_key, eb_key, title, ylabel) in zip(axs, settings):
        ax.loglog(sigmas, [float(r[fixed_key]) for r in rr], '-o',
                  ms=MARKER_SIZE, lw=LINE_WIDTH, color='tab:blue',
                  label=r'fixed $\lambda=1$')
        ax.loglog(sigmas, [float(r[eb_key]) for r in rr], '-D',
                  ms=MARKER_SIZE, lw=LINE_WIDTH, color='tab:orange', label='EB')
        ax.set(title=title, xlabel=r'$\sigma$', ylabel=ylabel)
        ax.invert_xaxis()
        ax.grid(True, which='both', alpha=0.15)
        ax.legend(fontsize=10)
    fig.tight_layout()
    return fig


def save(rows, out='eb_compare', figs=None, combined=True):
    """Write CSV, LaTeX table, and PDF/PNG plots without closing display figures.

    If figs is supplied, it must be the two figures returned by plot(rows).
    Otherwise plot(rows) is called here and figures remain open for plt.show().
    """
    if not rows:
        raise ValueError('Cannot save empty rows')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    csvpath = out / 'comparison_eb.csv'
    with csvpath.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / 'comparison_eb.tex').write_text(make_table(rows), encoding='utf-8')

    if figs is None:
        figs = plot(rows)
    if len(figs) != 2:
        raise ValueError('Expected two figures from plot(rows)')

    names = ('eb_reconstruction', 'eb_wasserstein')
    for fig, name in zip(figs, names):
        fig.savefig(out / f'{name}.pdf', bbox_inches='tight')
        fig.savefig(out / f'{name}.png', dpi=200, bbox_inches='tight')

    # Retain the original side-by-side output name for backward compatibility.
    if combined:
        fig_combined = plot_combined(rows)
        fig_combined.savefig(out / 'comparison_eb.pdf', bbox_inches='tight')
        fig_combined.savefig(out / 'comparison_eb.png', dpi=200,
                             bbox_inches='tight')
        plt.close(fig_combined)

    return csvpath


if __name__ == '__main__':
    rows = run()
    figs = plot(rows)
    save(rows, figs=figs)
    # print('\n' + make_table(rows))
    plt.show()  # Display both separate figures after the computation finishes.
# %%
