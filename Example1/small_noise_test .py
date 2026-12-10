# %%
"""Fixed good/bad model discrepancy under three prior scalings.
    bad_type="physical": xi_bad=c*T[(s-1)**(-a)] (existing case)
    bad_type="spectral": xi_bad,h=c*U_h@(s_h*b), b_j=min(j**gamma,cap)
"""

import csv
from math import lcm
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['text.usetex'] = True

from fred_prob import construct_problem, proj, src, sing, wn, truth
from bayes_post import compute_posterior, response, w2_dirac


def good(s):
    return np.exp(-3 * (s - 2.1)**2) - 0.6 * np.exp(-5 * (s - 4.2)**2)


"""lambda_sigma = sigma**p, alpha_sigma = sigma**(2-p)."""
def lam_rule(sigma, p):
    return sigma**p


"""Spectrally weighted bad discrepancy in observation coordinates.
    If A = U diag(s) V.T, define b_j = min(j**gamma, cap) and
        xi = c * sum_j s_j*b_j*u_j,  c = amp / ||s*b||_2.
    Thus ||xi||_2 = amp (on this mesh). In the infinite-rank model,
    b_j >= 1 and b_j <= cap, so xi is a valid element of Y whenever
    T is Hilbert-Schmidt, while T*xi is not in Range(T*T).
    """
def spectral_bad(svd, amp=0.03, gamma=0.5, cap=10.0):
    if not (np.isfinite(gamma) and gamma >= 0):
        raise ValueError('gamma must be finite and >= 0')
    if not (np.isfinite(cap) and cap >= 1):
        raise ValueError('cap must be finite and >= 1')
    if not (np.isfinite(amp) and amp > 0):
        raise ValueError('amp must be finite and > 0')

    U, s, _ = svd
    idx = np.arange(1, len(s) + 1, dtype=float)
    weights = np.minimum(np.power(idx, gamma), cap)
    coeff = s * weights
    norm = np.linalg.norm(coeff)
    if norm == 0:
        raise ValueError('Cannot construct spectral discrepancy for zero operator')
    return (amp / norm) * (U @ coeff)


"""Two continuous discrepancies, normalized just once.
    xi_good = cg * T(good)
    xi_bad  = cb * T((s-1)**(-a)), with 1/2 <= a < 1.
    The ``sing`` function in fred_prob.py must accept parameter ``a``.
    """
class Disc:
    def __init__(self, amp=0.03, norm_m=2048, nq=16384, a=0.99,
                 physical_bad=True):
        if not 0.5 <= a < 1.0:
            raise ValueError('The singular exponent a must satisfy 0.5 <= a < 1')
        self.a = float(a)
        self.nq = int(nq)
        self.cg = amp / np.linalg.norm(src(good, norm_m))
        # Important: use the SAME exponent for normalization and evaluation.
        self.cb = (amp / np.linalg.norm(sing(norm_m, a=self.a, nq=self.nq))
                   if physical_bad else None)
        self.cache = {}

    def coef(self, case, m):
        key = (case, int(m))
        if key not in self.cache:
            if case == 'good':
                z = self.cg * src(good, m)
            elif case == 'bad' and self.cb is not None:
                z = self.cb * sing(m, a=self.a, nq=self.nq)
            else:
                raise ValueError("case must be 'good' or 'bad'")
            self.cache[key] = z
        return self.cache[key]

    def shift(self, s):
        return truth(s) + self.cg * good(s)


"""Evaluate each (sigma, n, m) together; supports non-divisible grids.
    nested_noise=True:
        A common finest-grid N(0,1) realization is projected with ``wn``.
        This uses master dimension lcm(ms), not max(ms).
    nested_noise=False:
        Each distinct observation grid draws a separate N(0,I_m) vector.
        Useful if lcm(ms) is prohibitively large.
"""
def run(sigmas=None, ns=None, ms=None, ps=(0., 2., 3.),
        amp=0.03, seed=1234, a=0.99, nested_noise=True,
        max_master_size=2_000_000, bad_type='physical',
        gamma=0.5, cap=10.0):
    
    if sigmas is None:
        sigmas = 10.0**(-np.arange(1, 6, dtype=float))
    if ns is None:
        ns = [1000, 1500, 2000, 2500, 3000]
    if ms is None:
        ms = list(ns)

    sigmas = [float(s) for s in sigmas]
    ns = [int(n) for n in ns]
    ms = [int(m) for m in ms]
    if not (len(sigmas) == len(ns) == len(ms)) or not sigmas:
        raise ValueError('sigmas, ns and ms must have the same positive length')
    if any(s <= 0 for s in sigmas) or any(n <= 0 for n in ns) or any(m <= 0 for m in ms):
        raise ValueError('sigma, n and m must be positive')

    if bad_type not in ('physical', 'spectral'):
        raise ValueError("bad_type must be 'physical' or 'spectral'")

    rng = np.random.default_rng(seed)
    if nested_noise:
        # The exact least-common-multiple construction removes the former
        # requirement that each m divide max(ms).
        m_fine = lcm(*ms)
        if m_fine > max_master_size:
            raise ValueError(
                f'lcm(ms)={m_fine:,} is too large for the common noise grid. '
                'Choose nested_noise=False or change ms.'
            )
        print(f'Common finest observation dimension: {m_fine}', flush=True)
        master = rng.standard_normal(m_fine)
    else:
        print('Using independent standard-noise vectors for each grid.', flush=True)
        master = None

    disc = Disc(amp=amp, norm_m=2048, nq=16384, a=a,
                physical_bad=(bad_type == 'physical'))
    print(f'Bad discrepancy type: {bad_type}', flush=True)
    if bad_type == 'spectral':
        print(f'Spectral weights: gamma={gamma:g}, cap={cap:g}', flush=True)
    if bad_type == 'physical':
        print(f'Bad discrepancy exponent: a={disc.a:g}', flush=True)

    cache = {}
    rows = []
    for sigma, n, m in zip(sigmas, ns, ms):
        print(f'\nsigma={sigma:.0e}, n={n}, m={m}', flush=True)
        key = (n, m)

        if key not in cache:
            z = wn(m, master) if nested_noise else rng.standard_normal(m)
            base = construct_problem(n, m, 1.0, truth, noise_std=z)
            print('Computing SVD...', flush=True)
            svd = np.linalg.svd(base['A'], full_matrices=False)
            cache[key] = base, svd, z
        base, svd, z = cache[key]

        x_shift, shift_err2 = proj(disc.shift, n)
        for case in ('good', 'bad'):
            xi = (spectral_bad(svd, amp, gamma=gamma, cap=cap)
                  if case == 'bad' and bad_type == 'spectral'
                  else disc.coef(case, m))
            b_det = base['b_clean'] + xi
            # At p=2, alpha=1, giving a deterministic discrete reference.
            reg_lim = response(svd, b_det, 1.0, 1.0)
            pr = dict(
                base,
                sigma=sigma,
                xi_phys=xi,
                noise=sigma * z,
                b=b_det + sigma * z,
            )
            for p in ps:
                lam = lam_rule(sigma, p)
                po = compute_posterior(pr, lam, svd=svd)
                mu = po['mean']
                err_H = np.sqrt(np.linalg.norm(mu - base['x_true'])**2+ base['proj_err2'])

                d_phys = np.linalg.norm(response(svd, xi, sigma, lam))
                d_disc = np.linalg.norm(
                    response(svd, base['xi_disc'], sigma, lam)
                )
                row = dict(
                    sigma=sigma, n=n, m=m, case=case, p=p,
                    a=disc.a, bad_type=bad_type, gamma=gamma, cap=cap,
                    alpha=po['alpha'],
                    mean_norm=np.linalg.norm(mu),
                    err_H=err_H,
                    w2_truth=w2_dirac(
                        po, base['x_true'], base['proj_err2']
                    ),
                    w2_shift=(w2_dirac(po, x_shift, shift_err2)
                              if case == 'good' else np.nan),
                    w2_reg=np.sqrt(np.linalg.norm(mu - reg_lim)**2
                                   + po['cov_trace']),
                    w2_zero=np.sqrt(np.linalg.norm(mu)**2
                                    + po['cov_trace']),
                    trQ=po['cov_trace'],
                    phys_amp=d_phys,
                    disc_amp=d_disc,
                    xi_norm=np.linalg.norm(xi),
                    xi_disc=np.linalg.norm(base['xi_disc']),
                    proj_err=np.sqrt(base['proj_err2'])
                )
                rows.append(row)
                print(
                    f'  {case:4s}, p={p:g}: '
                    f'||mu||={row["mean_norm"]:.5e}, '
                    f'phys_amp={d_phys:.5e}', flush=True
                )

    g_proj, _ = proj(good, 2048)
    shift_norm = disc.cg * np.linalg.norm(g_proj)
    print(f'\nGood-shift theoretical L2 distance: {shift_norm:.6e}')
    return rows


"""plotting"""
def plot(rows):
    bad_type = rows[0].get('bad_type', 'physical') if rows else 'physical'
    bad_label = f'bad ({bad_type})'

    def grab(case, p):
        return sorted(
            (r for r in rows if r['case'] == case and r['p'] == p),
            key=lambda r: r['sigma'], reverse=True
        )

    figs = []
    title_fontsize = 15
    label_fontsize = 14
    legend_fontsize = 12

    # Figure 1: posterior mean norm (p=0)
    fig, ax = plt.subplots(figsize=(5, 4))
    markers = {'good': 'o', 'bad': 'D'}  
    labels = {'good': r'$T^*{\xi}\in\mathcal{R}(K)$','bad': r'$T^*{\xi}\notin\mathcal{R}(K)$'}

    for case in ('good', 'bad'):
        rr = grab(case, 0.)
        ax.loglog(
        [r['sigma'] for r in rr],
        [r['mean_norm'] for r in rr],
        linestyle='-',
        marker=markers[case],
        markersize=4,  
        label=labels[case]
        )
    # Reference growth rate: sigma^(-1/2)
    rr = grab('bad', 0.)
    sigmas = np.array([r['sigma'] for r in rr])
    vals = np.array([r['mean_norm'] for r in rr])
    # Normalize at the largest sigma (same starting point)
    ref = vals[0] * (sigmas / sigmas[0])**(-0.5)
    ax.loglog(
        sigmas, ref, 'k--',
        linewidth=1.5,
        label=r'reference: $\sigma^{-1/2}$'
    )
    ax.set_title(r'Posterior mean norm: $\lambda_{\sigma}=\sigma^{2p}, p=0$', fontsize=title_fontsize)
    ax.set_xlabel(r'$\sigma$', fontsize=label_fontsize)
    ax.set_ylabel(r'$\|\mu_{1}\|_{\mathcal{X}}$', fontsize=label_fontsize)
    ax.invert_xaxis()
    ax.grid(True, which='both', alpha=.15)
    ax.legend(fontsize=legend_fontsize)
    fig.tight_layout()
    figs.append(fig)
    
    # Figure 2: Wasserstein convergence (2p = 0, 2, 3)
    fig, ax = plt.subplots(figsize=(5, 4))
    curves = [
        ('good', 0., 'w2_shift', 'v', 'tab:green',
        r'$p=0:\ W_2(\pi_1,\delta_{m_*})$'),
        ('bad', 2., 'w2_reg', 'o', 'tab:blue',
        r'$p=1:\ W_2(\pi_1,\delta_{m_{\alpha_{*}}})$'),
        ('bad', 3., 'w2_zero', 'D', 'tab:red',
        r'$p=\frac{3}{2}:\ W_2(\pi_1,\delta_0)$')
    ]

    for case, p, key, marker, color, label in curves:
        rr = grab(case, p)
        ax.loglog(
            [r['sigma'] for r in rr],
            [r[key] for r in rr],
            linestyle='-',
            marker=marker,
            color=color,
            markersize=4,
            linewidth=1.5,
            label=label
        )
    ax.set_title('Posterior convergence',fontsize=15)
    ax.set_xlabel(r'$\sigma$', fontsize=label_fontsize)
    ax.set_ylabel(r'$W_2$', fontsize=label_fontsize)
    ax.invert_xaxis()
    ax.grid(True, which='both', alpha=.15)
    ax.legend(fontsize=legend_fontsize)
    fig.tight_layout()
    figs.append(fig)

    # Figure 3: reconstruction error (p=0)
    fig, ax = plt.subplots(figsize=(5, 4))
    markers = {'good': '>', 'bad': 'D'}
    colors = {'good': '#2A9D8F','bad': 'deeppink'}
    labels = {
        'good': r'$T^*{\xi}\in\mathcal{R}(K)$',
        'bad': r'$T^*{\xi}\notin\mathcal{R}(K)$'
    }

    for case in ('good', 'bad'):
        rr = grab(case, 0.)
        ax.loglog(
            [r['sigma'] for r in rr],
            [r['err_H'] for r in rr],
            linestyle='-',
            marker=markers[case],
            color=colors[case],
            markersize=4,
            label=labels[case]
        )

    # Reference growth rate: sigma^(-1/2)
    rr = grab('bad', 0.)
    sigmas = np.array([r['sigma'] for r in rr])
    vals = np.array([r['err_H'] for r in rr])
    ref = vals[0] * (sigmas / sigmas[0])**(-0.5)
    ax.loglog(
        sigmas, ref, 'k--',
        linewidth=1.5,
        label=r'reference: $\sigma^{-1/2}$'
    )
    ax.set_title(
        r'Reconstruction error: $\lambda_{\sigma}=\sigma^{2p},\, p=0$',
        fontsize=title_fontsize
    )
    ax.set_xlabel(r'$\sigma$', fontsize=label_fontsize)
    ax.set_ylabel(
        r'$\|\mu_{1}-f^*\|_{\mathcal X}$',
        fontsize=label_fontsize
    )
    ax.invert_xaxis()
    ax.grid(True, which='both', alpha=.15)
    ax.legend(fontsize=legend_fontsize)
    fig.tight_layout()
    figs.append(fig)

    # Figure 4: reconstruction errors (p=1 and p=3/2)
    fig, ax = plt.subplots(figsize=(5, 4))
    curves = [
        (2., 'o', 'tab:blue', r'$p=1$'),
        (3., 'D', 'tab:red', r'$p=\frac{3}{2}$')
    ]

    for p_code, marker, color, label in curves:
        rr = grab('bad', p_code)
        ax.loglog(
            [r['sigma'] for r in rr],
            [r['err_H'] for r in rr],
            linestyle='-',
            marker=marker,
            color=color,
            markersize=4,
            linewidth=1.5,
            label=label
        )

    ax.set_title('Reconstruction error', fontsize=title_fontsize)
    ax.set_xlabel(r'$\sigma$', fontsize=label_fontsize)
    ax.set_ylabel(
        r'$\|\mu_1-f^*\|_{\mathcal X}$',
        fontsize=label_fontsize
    )
    ax.invert_xaxis()
    ax.grid(True, which='both', alpha=.15)
    ax.legend(loc='lower left', bbox_to_anchor=(0.006, 0.04),fontsize=legend_fontsize)
    fig.tight_layout()
    figs.append(fig)

    return figs


# def plot_amp(rows):
#     bad_type = rows[0].get('bad_type', 'physical') if rows else 'physical'
#     rr = sorted(
#         (r for r in rows if r['case'] == 'bad' and r['p'] == 0.),
#         key=lambda r: r['sigma'],
#         reverse=True
#     )
#     sigmas = np.array([r['sigma'] for r in rr])
#     amps = np.array([r['phys_amp'] for r in rr])
#     fig, ax = plt.subplots(figsize=(5.5, 4))

#     # Numerical discrepancy amplification
#     ax.loglog(
#         sigmas, amps, '-o',
#         linewidth=1.8,
#         label=f'{bad_type} discrepancy response'
#     )

#     # Reference growth rate: sigma^(-1/2)
#     # Normalize at the largest sigma
#     ref = amps[0] * (sigmas / sigmas[0])**(-0.5)
#     ax.loglog(
#         sigmas, ref, 'k--',
#         linewidth=1.5,
#         label=r'Reference: $\sigma^{-1/2}$'
#     )
#     ax.set(
#         xlabel=r'$\sigma$',
#         ylabel=r'$\|d_{\sigma,h}\|_X$',
#         title='Discrepancy amplification'
#     )
#     ax.invert_xaxis()
#     ax.grid(True, which='both', alpha=.25)
#     ax.legend(fontsize=9)
#     fig.tight_layout()

#     return fig


def save(rows, path='refine.csv'):
    if not rows:
        raise ValueError('No results to save')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


"""Main function"""
if __name__ == '__main__':
    # Edit the following values to set the mesh/noise experiment.
    sigmas = 10.0**(-np.arange(2, 8, dtype=float))
    ns = [3000] * len(sigmas)
    ms = [3000] * len(sigmas)
    a = 0.9  # Only used when bad_type='physical'.
    bad_type = 'spectral'  # Switch to 'physical' for the original bad case.
    gamma = 1  # High-frequency strengthening; 0 is original spectral case.
    cap = 100  # Bounded weights preserve the infinite-dimensional model.

    rows = run(
        sigmas=sigmas, ns=ns, ms=ms,
        ps=(0., 2., 3.), amp=0.1, seed=1234,
        a=a, nested_noise=True, bad_type=bad_type,
        gamma=gamma, cap=cap,
    )
    save(rows, 'refine.csv')

    figs = plot(rows)
    names = ['mean_norm', 'w2_convergence', 'reconstruction_error1', 'reconstruction_error2']
    for fig, name in zip(figs, names):
        fig.savefig(f'{name}_refine.pdf', bbox_inches='tight')

    # fig_amp = plot_amp(rows)
    # fig_amp.savefig('amplification.pdf', bbox_inches='tight')
    plt.show()
# %%