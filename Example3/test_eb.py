# %%
"""Empirical-Bayes versus fixed-lambda test for the 2D Poisson inverse source problem.

This file ONLY performs experiments and produces figures.
The EB method itself is implemented separately in eb.py.

Required companion files:
    - poisson_prob.py
    - bayes_post.py
    - eb.py
"""

from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt

from poisson_prob import construct_problem, wn, truth, field, point_std
from bayes_post import compute_posterior, w2_dirac
from eb import EBLikelihood, estimate_lambda


# =========================
# plotting style
# =========================
plt.rcParams['text.usetex'] = True

TITLE_SIZE = 15
LABEL_SIZE = 14
LEGEND_SIZE = 12
LINE_WIDTH = 1.5
TICK_SIZE = 11
MARKER_SIZE = 4
FIG_DPI = 220


# =========================
# experiment settings
# =========================
M = 1000
SIGMAS = 10.0**(-np.arange(2, 7, dtype=float))   # 1e-2,...,1e-6
DETAIL_SIGMAS = (1e-3, 1e-4)

LAMBDA_FIXED = 1.0
LAMBDA_BOUNDS = (1e-12, 1e6)

NOISE_SEED = 2026

# plotting resolutions
GRID_SIZE_EB = 141
PLOT_MAX = 170       # for 2D marginal std images
SURF_MAX = 90        # for 3D surface plots
REF_M = M + 500      # finer spectral reference for projection of truth


# =========================
# basic checks and helpers
# =========================
def check_eb_formula():
    """Verify that the diagonal evidence formula agrees with the dense one."""
    rng = np.random.default_rng(17)
    s = np.array([1.0, 0.5, 0.5, 0.125, 0.06])
    b = rng.normal(size=s.size)
    sigma = 0.3

    diagonal = dict(svals=s, b=b, sigma=sigma)
    dense = dict(A=np.diag(s), b=b, sigma=sigma)

    e_diag = EBLikelihood(diagonal)
    e_dense = EBLikelihood(dense)

    for lam in (0.01, 1.0, 10.0, 100.0):
        np.testing.assert_allclose(
            e_diag.loglike_lambda(lam),
            e_dense.loglike_lambda(lam),
            rtol=1e-11, atol=1e-11
        )
    print('EB formula check passed.', flush=True)


def diagnose(pr, post):
    """Return reconstruction error and W2 distance."""
    x = pr['x_true']
    proj_err2 = float(pr['proj_err2'])

    err = float(np.sqrt(np.linalg.norm(post['mean'] - x)**2 + proj_err2))
    w2 = w2_dirac(post, x, proj_err2)

    np.testing.assert_allclose(
        w2*w2, err*err + post['cov_trace'], rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        np.sum(post['cov_diag']), post['cov_trace'], rtol=1e-10, atol=1e-12
    )

    return dict(
        err=err,
        w2=w2,
        cov_trace=float(post['cov_trace'])
    )


def run(sigmas=SIGMAS, M=M, lam_fixed=LAMBDA_FIXED, seed=NOISE_SEED,
        lambda_bounds=LAMBDA_BOUNDS, grid_size=GRID_SIZE_EB):
    """Compute fixed-lambda and EB posteriors for all sigma values."""
    master = np.random.default_rng(seed).standard_normal((M, M))
    z = wn(M, master)   # same standard Gaussian realization for all sigma

    experiments = []
    for sigma in sigmas:
        sigma = float(sigma)
        pr = construct_problem(
            M, sigma, mode='full', noise_std=z, ref_M=REF_M
        )

        # fixed lambda
        post_fixed = compute_posterior(pr, lam_fixed)

        # EB lambda from separate eb.py
        eb = estimate_lambda(
            pr, lambda_bounds=lambda_bounds, grid_size=grid_size
        )
        post_eb = compute_posterior(pr, eb['lam_hat'])

        d_fixed = diagnose(pr, post_fixed)
        d_eb = diagnose(pr, post_eb)

        row = dict(
            sigma=sigma,
            M=M,
            n=M*M,
            lam_fixed=lam_fixed,
            err_fixed=d_fixed['err'],
            w2_fixed=d_fixed['w2'],
            trC_fixed=d_fixed['cov_trace'],
            lam_eb=eb['lam_hat'],
            alpha_eb=eb['alpha_hat'],
            eb_loglik=eb['loglik'],
            eb_boundary=eb['boundary'],
            err_eb=d_eb['err'],
            w2_eb=d_eb['w2'],
            trC_eb=d_eb['cov_trace'],
            proj_err=np.sqrt(pr['proj_err2'])
        )

        print(f'\nsigma={sigma:.0e}, M={M}, n={M*M:,}', flush=True)
        print(f'  fixed lambda=1: err={d_fixed["err"]:.6e}, '
              f'W2={d_fixed["w2"]:.6e}, trC={d_fixed["cov_trace"]:.6e}', flush=True)
        print(f'  EB lambda={eb["lam_hat"]:.6g}: err={d_eb["err"]:.6e}, '
              f'W2={d_eb["w2"]:.6e}, trC={d_eb["cov_trace"]:.6e}', flush=True)
        if eb['boundary'] != 'interior':
            print('  WARNING: EB optimum touches the search interval boundary.', flush=True)

        experiments.append(dict(
            pr=pr,
            post_fixed=post_fixed,
            post_eb=post_eb,
            eb=eb,
            row=row
        ))
    return experiments


# =========================
# field evaluation
# =========================
def compute_detail_fields(case, plot_max=PLOT_MAX):
    """Evaluate true source, posterior means, and pointwise std on a plotting grid."""
    pr = case['pr']
    M = pr['M']

    stride = max(1, int(np.ceil(M / plot_max)))

    xy, mean_fixed = field(case['post_fixed']['mean'], M, stride)
    xy2, mean_eb = field(case['post_eb']['mean'], M, stride)
    np.testing.assert_array_equal(xy, xy2)

    true_field = truth(xy[:, None], xy[None, :])

    std_fixed = point_std(case['post_fixed']['cov_diag'], M, coords=xy)
    std_eb = point_std(case['post_eb']['cov_diag'], M, coords=xy)

    return dict(
        xy=xy,
        true=true_field,
        mean_fixed=mean_fixed,
        mean_eb=mean_eb,
        std_fixed=std_fixed,
        std_eb=std_eb
    )


# =========================
# plotting routines
# =========================
def plot_true_surface(M=M, surf_max=SURF_MAX):
    """Standalone 3D surface plot of the true source."""
    xy = np.linspace(0.0, 1.0, surf_max)
    X, Y = np.meshgrid(xy, xy, indexing='ij')
    Z = truth(X, Y)

    fig = plt.figure(figsize=(6.4, 5.0))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_surface(
        X, Y, Z,
        color='#9EDCF3',                    # 明亮的浅蓝色
        edgecolor=(0.25, 0.45, 0.60, 0.25), # 淡蓝灰色网格线
        linewidth=0.20,
        antialiased=True,
        shade=True,
        alpha=0.96
    )

    ax.set_title('True source function', fontsize=TITLE_SIZE)
    ax.set_xlabel(r'$x$', fontsize=LABEL_SIZE)
    ax.set_ylabel(r'$y$', fontsize=LABEL_SIZE)
    ax.set_zlabel(r'$f^\ast(x,y)$', fontsize=LABEL_SIZE, labelpad=6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.view_init(elev=28, azim=-56)
    ax.tick_params(labelsize=TICK_SIZE)
    fig.tight_layout()
    return fig


def plot_reconstruction_error(rows):
    """Standalone log-log plot of reconstruction error."""
    sigmas = np.array([r['sigma'] for r in rows], dtype=float)
    err_fixed = np.array([r['err_fixed'] for r in rows], dtype=float)
    err_eb = np.array([r['err_eb'] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(5.2, 4.1))
    ax.loglog(
        sigmas, err_fixed, '-o',
        linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
        color='mediumblue', label=r'fixed $\lambda=1$'
    )
    ax.loglog(
        sigmas, err_eb, '-D',
        linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
        color='mediumvioletred', label='EB'
    )

    ax.set_title('Reconstruction error', fontsize=TITLE_SIZE)
    ax.set_xlabel(r'$\sigma$', fontsize=LABEL_SIZE)
    ax.set_ylabel(r'$\|\mu_1-f^\ast\|_{\mathcal X}$', fontsize=LABEL_SIZE)
    ax.invert_xaxis()
    ax.grid(True, which='both', alpha=0.15)
    ax.legend(fontsize=LEGEND_SIZE, loc='best')
    ax.tick_params(labelsize=TICK_SIZE)
    fig.tight_layout()
    return fig


def plot_wasserstein(rows):
    """Standalone log-log plot of Wasserstein distance."""
    sigmas = np.array([r['sigma'] for r in rows], dtype=float)
    w2_fixed = np.array([r['w2_fixed'] for r in rows], dtype=float)
    w2_eb = np.array([r['w2_eb'] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(5.2, 4.1))
    ax.loglog(
        sigmas, w2_fixed, '-o',
        linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
        color='mediumblue', label=r'fixed $\lambda=1$'
    )
    ax.loglog(
        sigmas, w2_eb, '-D',
        linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
        color='mediumvioletred', label='EB'
    )

    ax.set_title(r'Wasserstein distance', fontsize=TITLE_SIZE)
    ax.set_xlabel(r'$\sigma$', fontsize=LABEL_SIZE)
    ax.set_ylabel(r'$W_2(\pi_1,\delta_{f^\ast})$', fontsize=LABEL_SIZE)
    ax.invert_xaxis()
    ax.grid(True, which='both', alpha=0.15)
    ax.legend(fontsize=LEGEND_SIZE, loc='best')
    ax.tick_params(labelsize=TICK_SIZE)
    fig.tight_layout()
    return fig


def plot_recon_surface(case, data, method='fixed', surf_max=SURF_MAX):
    """Standalone 3D surface plot of a reconstructed source."""
    xy = data['xy']
    stride = max(1, int(np.ceil(xy.size / surf_max)))
    xy = xy[::stride]

    X, Y = np.meshgrid(xy, xy, indexing='ij')

    sigma = case['pr']['sigma']
    exp = int(round(np.log10(sigma)))

    if method == 'fixed':
        Z = data['mean_fixed'][::stride, ::stride]
        title = rf'Reconstructed source ($\lambda=1$, $\sigma=10^{{{exp}}}$)'
    elif method == 'eb':
        Z = data['mean_eb'][::stride, ::stride]
        lam = case['eb']['lam_hat']
        title = rf'Reconstructed source (EB, 'rf'$\lambda={lam:.3g}$, $\sigma=10^{{{exp}}}$)'
    else:
        raise ValueError("method must be 'fixed' or 'eb'")

    fig = plt.figure(figsize=(6.4, 5.0))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_surface(
        X, Y, Z,
        color='#4A7EC2',
        edgecolor=(0.12, 0.25, 0.44, 0.25),
        linewidth=0.20,
        antialiased=True,
        shade=True,
        alpha=0.96
    )

    ax.set_title(title, fontsize=TITLE_SIZE)
    ax.set_xlabel(r'$x$', fontsize=LABEL_SIZE)
    ax.set_ylabel(r'$y$', fontsize=LABEL_SIZE)
    ax.set_zlabel(r'$\mu_1(x,y)$', fontsize=LABEL_SIZE, labelpad=6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.view_init(elev=28, azim=-56)
    ax.tick_params(labelsize=TICK_SIZE)
    fig.tight_layout()
    return fig


def plot_std2d(case, data, method='fixed'):
    """Standalone 2D image of pointwise marginal standard deviation."""
    xy = data['xy']
    sigma = case['pr']['sigma']
    exp = int(round(np.log10(sigma)))

    if method == 'fixed':
        Z = data['std_fixed']
        title = rf'Marginal std ($\lambda=1$, $\sigma=10^{{{exp}}}$)'
    elif method == 'eb':
        Z = data['std_eb']
        lam = case['eb']['lam_hat']
        title = rf'Marginal std (EB, $\sigma=10^{{{exp}}}$)'
    else:
        raise ValueError("method must be 'fixed' or 'eb'")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(
        Z.T,
        extent=(xy[0], xy[-1], xy[0], xy[-1]),
        origin='lower',
        aspect='equal',
        interpolation='nearest',
        cmap='viridis'
    )
    ax.set_title(title, fontsize=TITLE_SIZE)
    ax.set_xlabel(r'$x$', fontsize=LABEL_SIZE)
    ax.set_ylabel(r'$y$', fontsize=LABEL_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=TICK_SIZE)
    fig.tight_layout()
    return fig


# =========================
# save outputs
# =========================
def save_csv(rows, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'eb_poisson_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, path):
    path = Path(path)
    fig.savefig(path.with_suffix('.png'),
                dpi=FIG_DPI, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'),
                bbox_inches='tight')
    plt.show()


def main():
    check_eb_formula()

    out = Path(__file__).resolve().parent / 'figures'
    out.mkdir(parents=True, exist_ok=True)

    experiments = run()
    rows = [case['row'] for case in experiments]
    save_csv(rows, out)

    # 1. true function: standalone 3D figure
    fig = plot_true_surface()
    save_figure(fig, out / 'true_source_3d')

    # 2. convergence curves
    fig = plot_reconstruction_error(rows)
    save_figure(fig, out / 'reconstruction_error_curve')

    fig = plot_wasserstein(rows)
    save_figure(fig, out / 'wasserstein_curve')

    # 3. detailed plots for sigma = 1e-3 and 1e-4
    exp_map = {float(case['pr']['sigma']): case for case in experiments}
    for sigma in DETAIL_SIGMAS:
        case = exp_map[float(sigma)]
        data = compute_detail_fields(case)

        # fixed-lambda reconstruction surface
        fig = plot_recon_surface(case, data, method='fixed')
        save_figure(fig, out / f'recon3d_fixed_sigma_{sigma:.0e}')

        # EB reconstruction surface
        fig = plot_recon_surface(case, data, method='eb')
        save_figure(fig, out / f'recon3d_eb_sigma_{sigma:.0e}')

        # fixed-lambda marginal std
        fig = plot_std2d(case, data, method='fixed')
        save_figure(fig, out / f'std2d_fixed_sigma_{sigma:.0e}')

        # EB marginal std
        fig = plot_std2d(case, data, method='eb')
        save_figure(fig, out / f'std2d_eb_sigma_{sigma:.0e}')

        print(f'Saved detailed figures for sigma={sigma:.0e}', flush=True)
        plt.show()

    print(f'\nAll figures and CSV results have been saved to:\n  {out}', flush=True)


if __name__ == '__main__':
    main()

# %%