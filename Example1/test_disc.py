# %%

"""Discretization-only Fredholm experiment.No artificial physical 
    discrepancy is added.  Data are projected from the continuous 
    forward model, whereas inversion uses the finite-dimensional A_h.
"""

import csv
from math import lcm
import matplotlib.pyplot as plt
import numpy as np

from fred_prob import construct_problem, wn, truth
from bayes_post import compute_posterior, response, w2_dirac

# Match the formatting of the preceding fixed-discrepancy experiment.
plt.rcParams['text.usetex'] = True

TITLE_SIZE = 15
LABEL_SIZE = 14
LEGEND_SIZE = 12
MARKER_SIZE = 4
LINE_WIDTH = 1.5

# Two reconstructions from the refining-mesh schedule.
RECON_CASES = ((1e-3, 512), (1e-4, 1024))


"""lambda_sigma=sigma**p, alpha=sigma**(2-p)."""
def lam_rule(sigma, p=0.):
    return sigma**p


"""Compare three discretization schedules under coupled white noise.
    ``schedules`` maps each scenario name to a list of parameter dimensions,
    one dimension per sigma. Observation dimension is always m=2*n.
    Returns one row per (sigma, scheme), including the single-noise
    reconstruction error, exact RMS W2 over Gaussian observation noise,
    and the diagnostic ratio ||xi_h|| / alpha**(1/4).
    """
def run(sigmas=None, schedules=None, p=0., seed=2026,
        max_master_size=2_000_000, recon_out=None,
        recon_cases=RECON_CASES):
    if sigmas is None:
        sigmas = 10.0**(-np.arange(2, 7, dtype=float))
    if schedules is None:
        schedules = {
            'refined':  [64, 128, 256, 512, 1024],
            'coarse16': [512, 512, 512, 512, 512],
            'coarse8':  [256, 256, 256, 256, 256],
        }

    sigmas = [float(s) for s in sigmas]
    schedules = {name: [int(n) for n in ns]
                 for name, ns in schedules.items()}

    if not sigmas or not schedules:
        raise ValueError('sigmas and schedules must be nonempty')
    if any(not np.isfinite(s) or s <= 0 for s in sigmas):
        raise ValueError('All noise levels must be positive and finite')
    if len(set(sigmas)) != len(sigmas):
        raise ValueError('Noise levels must be distinct')
    if any(len(ns) != len(sigmas) for ns in schedules.values()):
        raise ValueError('Each schedule must have one n per sigma')

    all_ns = [n for ns in schedules.values() for n in ns]
    if any(n <= 0 for n in all_ns):
        raise ValueError('All mesh dimensions must be positive')
    if not np.isfinite(p) or p >= 2:
        raise ValueError('Require code p < 2 so alpha_sigma -> 0')

    # Use the same isonormal white-noise realization on every observation grid.
    # Since all observation partitions are uniform, wn(m, master) performs
    # normalized block sums for nested grids of sizes dividing m_fine.
    m_fine = lcm(*(2*n for n in all_ns))
    if m_fine > max_master_size:
        raise ValueError(
            f'lcm of observation dimensions is {m_fine:,}; '
            'choose compatible mesh sizes or raise max_master_size'
        )
    rng = np.random.default_rng(seed)
    master = rng.standard_normal(m_fine)
    print(f'Common white-noise dimension: {m_fine}', flush=True)

    cache = {}
    rows = []

    for k, sigma in enumerate(sigmas):
        lam = lam_rule(sigma, p)
        alpha = sigma**2 / lam

        for name, ns in schedules.items():
            n = ns[k]
            m = 2*n

            if n not in cache:
                z = wn(m, master)
                base = construct_problem(n, m, 1.0, truth, noise_std=z)
                svd = np.linalg.svd(base['A'], full_matrices=False)
                cache[n] = base, svd, z
            base, svd, z = cache[n]

            A = base['A']
            x_true = base['x_true']
            proj_err2 = float(base['proj_err2'])
            b_clean = base['b_clean']

            # Difference between projected continuous data and fitted model.
            # No external discrepancy is inserted into the observations.
            xi_disc = b_clean - A @ x_true
            xi_norm = np.linalg.norm(xi_disc)

            pr = dict(
                base,
                sigma=sigma,
                xi_phys=np.zeros(m),
                noise=sigma*z,
                b=b_clean + sigma*z
            )
            post = compute_posterior(pr, lam, svd=svd)
            mu = post['mean']
            trQ = float(post['cov_trace'])

            # Single-noise reconstruction error in the continuous X norm.
            # Projection and finite-dimensional errors are orthogonal.
            err_H = np.sqrt(
                np.linalg.norm(mu - x_true)**2 + proj_err2
            )

            # Additional theory-specific diagnostics saved in the CSV:
            # exact E[W2**2] (no Monte Carlo required), and the response to
            # the discrepancy alone.
            mu_det = response(svd, b_clean, sigma, lam)
            _, s, _ = svd
            den = s**4 + alpha
            noise_var = sigma**2 * np.sum(s**6 / den**2)
            err_rms = np.sqrt(
                np.linalg.norm(mu_det - x_true)**2
                + proj_err2 + noise_var
            )
            w2_rms = np.sqrt(err_rms**2 + trQ)
            disc_amp = np.linalg.norm(response(svd, xi_disc, sigma, lam))

            rows.append(dict(
                sigma=sigma,
                scheme=name,
                n=n, m=m,
                p=p, alpha=alpha,
                xi_h=xi_norm,
                xi_ratio=xi_norm/alpha**0.25,
                disc_amp=disc_amp,
                err_H=err_H,
                err_rms=err_rms,
                w2_cont=w2_dirac(post, x_true, proj_err2),
                w2_rms=w2_rms,
                proj_err=np.sqrt(proj_err2),
                trQ=trQ,
                noise_var=noise_var,
                mean_norm=np.linalg.norm(mu),
            ))

        dims = ', '.join(f'{name}: n={ns[k]}'
                         for name, ns in schedules.items())
        print(f'sigma={sigma:.0e}; {dims}', flush=True)

    # Reconstruct at separately requested (sigma,n) pairs, even when they do
    # not belong to the refining schedule. Reuse the cached matrix SVD and
    # the same coupled white-noise realization on each observation grid.
    if recon_out is not None:
        for target_sigma, target_n in recon_cases:
            target_sigma = float(target_sigma)
            target_n = int(target_n)
            target_m = 2 * target_n
            if target_sigma <= 0 or target_n <= 0:
                raise ValueError('Reconstruction sigma and n must be positive')

            if target_n not in cache:
                if m_fine % target_m:
                    raise ValueError(
                        f'Reconstruction m={target_m} must divide the common '
                        f'noise dimension {m_fine}; include n={target_n} in '
                        'a mesh schedule or adjust the common noise grid.'
                    )
                z = wn(target_m, master)
                base = construct_problem(target_n, target_m, 1.0,
                                         truth, noise_std=z)
                svd = np.linalg.svd(base['A'], full_matrices=False)
                cache[target_n] = base, svd, z
            base, svd, z = cache[target_n]

            target_lam = lam_rule(target_sigma, p)
            target_alpha = target_sigma**2 / target_lam
            pr = dict(base, sigma=target_sigma,
                      xi_phys=np.zeros(target_m),
                      noise=target_sigma*z,
                      b=base['b_clean']+target_sigma*z)
            post = compute_posterior(pr, target_lam, svd=svd)

            _, ss, Vt = svd
            q = target_sigma**2 * ss**2 / (ss**4 + target_alpha)
            var_diag = (Vt.T**2) @ q
            trQ = float(post['cov_trace'])
            if not np.isclose(np.sum(var_diag), trQ,
                              rtol=1e-7, atol=1e-12):
                raise RuntimeError('Posterior covariance trace mismatch')

            recon_out[(target_sigma, target_n)] = dict(
                sigma=target_sigma, n=target_n,
                mean=post['mean'].copy(),
                var_diag=np.maximum(var_diag, 0),
                cov_trace=trQ,
            )
            print(f'Reconstruction sigma={target_sigma:.0e}, '
                  f'n={target_n} prepared', flush=True)

    return rows


def plot(rows):
    """Return three separate, consistently formatted publication figures."""
    if not rows:
        raise ValueError('Cannot plot an empty result set')

    styles = {
        'refined':  dict(marker='o', color='tab:purple',
                         label='refined mesh'),
        'coarse16': dict(marker='s', color='tab:green',
                         label=r'fixed mesh $n=256$'),
        'coarse8':  dict(marker='D', color='tab:red',
                         label=r'fixed mesh $n=128$'),
    }

    # Preserve the order used in the experiment. Non-default scenario names
    # are still plotted rather than silently omitted.
    names = list(dict.fromkeys(r['scheme'] for r in rows))
    fallback = [
        ('tab:green', '^'), ('tab:purple', 'v'),
        ('tab:brown', 'P'), ('tab:gray', 'X')
    ]
    extra = 0
    for name in names:
        if name not in styles:
            color, marker = fallback[extra % len(fallback)]
            styles[name] = dict(marker=marker, color=color, label=name)
            extra += 1

    def grab(name):
        return sorted(
            (r for r in rows if r['scheme'] == name),
            key=lambda r: r['sigma'], reverse=True
        )

    figs = []
    settings = [
        ('xi_ratio',
         'Discretization condition',
         r'$\|\xi_h\|_{\mathcal{Y}}/\alpha_{\sigma}^{1/4}$'),
        ('err_H',
         'Reconstruction error',
         r'$\|\mu_{h}-P_{\mathcal{H}}f^*\|_{\mathcal{X}}$'),
        ('w2_cont',
         'Posterior convergence',
         r'$W_2(\pi_{1,h},\delta_{P_{\mathcal{H}}f^*})$'),
    ]

    for key, title, ylabel in settings:
        fig, ax = plt.subplots(figsize=(5, 4))
        for name in names:
            rr = grab(name)
            style = styles[name]
            ax.loglog(
                [r['sigma'] for r in rr],
                [r[key] for r in rr],
                linestyle='-',
                marker=style['marker'],
                markersize=MARKER_SIZE,
                linewidth=LINE_WIDTH,
                color=style['color'],
                label=style['label']
            )

        ax.set_title(title, fontsize=TITLE_SIZE)
        ax.set_xlabel(r'$\sigma$', fontsize=LABEL_SIZE)
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
        ax.invert_xaxis()  # sigma decreases from left to right
        ax.grid(True, which='both', alpha=.15)
        ax.legend(fontsize=LEGEND_SIZE, loc='best')
        fig.tight_layout()
        figs.append(fig)

    return figs


"""Plot the true solution, posterior mean, and +/-2 marginal std.
    The parameter basis is orthonormal piecewise constant on [1,5].  
    We plot them as step functions, rather than interpolating the variance.
"""
def plot_recon(recon, cases=RECON_CASES):
    figs = []
    for target_sigma, n in cases:
        key = (target_sigma, n)
        if key not in recon:
            raise ValueError(
                f'Missing reconstruction at sigma={target_sigma:g}, n={n}. '
                'Check the refined schedule and requested sigmas.'
            )
        data = recon[key]
        ds = 4.0 / n
        edges = np.linspace(1.0, 5.0, n+1)
        # Repeat cell endpoints, producing the exact piecewise-constant plot.
        x_step = np.repeat(edges, 2)[1:-1]
        mean = data['mean'] / np.sqrt(ds)
        std = np.sqrt(data['var_diag'] / ds)
        mean_step = np.repeat(mean, 2)
        low = np.repeat(mean - 2.0*std, 2)
        high = np.repeat(mean + 2.0*std, 2)

        grid = np.linspace(1.0, 5.0, 1601)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(grid, truth(grid), 'k--', linewidth=1.6,
                label='true function', zorder=3)
        ax.fill_between(x_step, low, high, color='tab:blue', alpha=0.20,
                        linewidth=0,
                        label=r'$\pm 2$ marginal std', zorder=1)
        ax.plot(x_step, mean_step, color='tab:blue', linewidth=1.5,
                label='posterior mean', zorder=2)
        ax.set_xlim(1.0, 5.0)
        exponent = int(round(-np.log10(target_sigma)))
        ax.set_title(rf'Reconstruction: $\sigma=10^{{-{exponent}}}$, $n={n}$',
                     fontsize=TITLE_SIZE)
        ax.set_xlabel(r'$s$', fontsize=LABEL_SIZE)
        ax.set_ylabel(r'$f(s)$', fontsize=LABEL_SIZE)
        ax.grid(True, which='both', alpha=.05)
        # Reorder legend so the band appears after the mean curve.
        handles, labels = ax.get_legend_handles_labels()
        ax.legend([handles[i] for i in (0, 2, 1)],
                  [labels[i] for i in (0, 2, 1)],
                  fontsize=12, loc='upper left')
        fig.tight_layout()
        figs.append(fig)
    return figs


def save(rows, path='disc_mesh.csv'):
    if not rows:
        raise ValueError('Cannot save an empty result set')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


"""Main function"""
if __name__ == '__main__':
    sigmas = 10.0**(-np.arange(2, 9, dtype=float))
    schedules = {
        'refined':  [32, 64, 128, 256, 512, 1024, 2048],
        'coarse16': [256, 256, 256, 256, 256, 256, 256],
        'coarse8':  [128, 128, 128, 128, 128, 128, 128],
    }

    # Code p=0 is manuscript p=0: lambda_sigma=1, alpha_sigma=sigma**2.
    recon = {}
    rows = run(sigmas=sigmas, schedules=schedules, p=0., seed=2026,
               recon_out=recon)
    save(rows, 'disc_mesh.csv')

    figs = plot(rows)
    names = ['disc_condition', 'disc_reconstruction', 'disc_w2']
    for fig, name in zip(figs, names):
        fig.savefig(f'{name}.pdf', bbox_inches='tight')
        fig.savefig(f'{name}.png', dpi=200, bbox_inches='tight')

    # Reuse the posterior calculations above: no extra SVDs are required.
    figs_recon = plot_recon(recon)
    for fig, (sigma, n) in zip(figs_recon, RECON_CASES):
        exponent = int(round(-np.log10(sigma)))
        name = f'recon_sig1e-{exponent}_n{n}'
        fig.savefig(f'{name}.pdf', bbox_inches='tight')
        fig.savefig(f'{name}.png', dpi=200, bbox_inches='tight')

    plt.show()
# %%