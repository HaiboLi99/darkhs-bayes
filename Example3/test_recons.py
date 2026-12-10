# %%
"""Single-observation posterior reconstruction for the 2D Poisson source problem.

Run with poisson_prob.py and bayes_post.py in the same directory.
Fourier-sine Galerkin coordinates are L2-orthonormal; the 2D forward
operator is diagonal, so no million-by-million matrix or dense SVD is formed.

Two 2D plots are produced:
  poisson_recons: true source, posterior mean, error, pointwise marginal std;
  poisson_boundary_comparison: correct versus misspecified Dirichlet boundary.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from poisson_prob import (construct_problem, mat, obs, truth, harmonic,
                          field, point_std)
from bayes_post import compute_posterior, response, w2_dirac

TITLE_SIZE = 15
LABEL_SIZE = 12
LEGEND_SIZE = 11


def check_conditioning(seed=1234):
    """Independent finite-dimensional Gaussian conditioning check at M=3."""
    pr = construct_problem(3, 1e-3, beta=0.1, mode='mismatch',
                           seed=seed, ref_M=96)
    lam = 0.8
    po = compute_posterior(pr, lam, return_covariance=True)
    # Explicit, independently constructed dense Bayesian conditioning.
    A = np.diag(pr['svals'])
    C0 = lam*(A.T @ A)
    S = A @ C0 @ A.T + pr['sigma']**2*np.eye(A.shape[0])
    mean_ref = C0 @ A.T @ np.linalg.solve(S, pr['b'])
    cov_ref = C0-C0 @ A.T @ np.linalg.solve(S, A @ C0)
    mean_rel = np.linalg.norm(mean_ref-po['mean'])/max(1., np.linalg.norm(mean_ref))
    cov_rel = np.linalg.norm(cov_ref-po['covariance'])/max(1.,np.linalg.norm(cov_ref))
    print(f'Independent Gaussian conditioning: mean={mean_rel:.2e}, '
          f'covariance={cov_rel:.2e}')
    assert mean_rel < 1e-8 and cov_rel < 1e-8

    # Verify the old dense-SVD branch still agrees with the new diagonal branch.
    dense_prob = dict(A=A, b=pr['b'], sigma=pr['sigma'])
    p_dense = compute_posterior(dense_prob, lam)
    np.testing.assert_allclose(p_dense['mean'], po['mean'], atol=1e-10)
    np.testing.assert_allclose(p_dense['cov_diag'], po['cov_diag'], atol=1e-10)
    np.testing.assert_allclose(response(pr['svals'], pr['xi_phys'],pr['sigma'],lam),
                               response(np.linalg.svd(A), pr['xi_phys'],pr['sigma'],lam),
                               atol=1e-10)


def run(M=512, sigma=1e-6, lam=1.0, beta=0.1,
        mode='full', seed=2026, noise_std=None, *,
        x_coef=None, proj_err2=None, ref_M=None, check=True):
    """Create one 2D Poisson problem and compute its Gaussian posterior.

    M: number of Fourier-sine modes IN EACH spatial dimension; total M*M.
    mode='full' (correct homogeneous boundary) or 'mismatch' (true right
    boundary beta*sin(pi*y), but working model retains zero boundary).
    One fixed standard Gaussian vector can be passed as noise_std.
    x_coef/proj_err2 allow projection reuse when comparing both models.
    """
    pr = construct_problem(M, sigma, beta=beta, mode=mode, seed=seed,
                           noise_std=noise_std, x_coef=x_coef,
                           proj_err2=proj_err2, ref_M=ref_M)
    po = compute_posterior(pr, lam)
    x, mu = pr['x_true'], po['mean']
    err_sq = np.linalg.norm(mu-x)**2 + pr['proj_err2']
    err_H = np.sqrt(err_sq)
    rel_err = err_H/max(np.sqrt(np.dot(x,x)+pr['proj_err2']),1e-15)
    w2 = w2_dirac(po, x, pr['proj_err2'])
    res = np.linalg.norm(pr['svals']*mu-pr['b'])/max(np.linalg.norm(pr['b']),1e-15)
    disc = np.linalg.norm(pr['xi_disc'])
    phys = np.linalg.norm(pr['xi_phys'])

    # Check the data model, posterior covariance and W2 decomposition.
    np.testing.assert_allclose(pr['b'],pr['b_clean']+pr['xi_phys']+pr['noise'],
                               rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(po['cov_diag'].sum(), po['cov_trace'],rtol=1e-11)
    np.testing.assert_allclose(w2*w2,err_sq+po['cov_trace'],rtol=1e-11)
    assert np.all(po['cov_diag']>=-1e-13)
    assert pr['proj_err2']>=0
    assert disc==0.0  # Exact spectral Galerkin: T and P_M commute.
    if check:
        s2d = 2/(np.arange(1,M+1,dtype=float)[:,None]**2+
                 np.arange(1,M+1,dtype=float)[None,:]**2)
        np.testing.assert_allclose(pr['svals'],s2d.ravel(),rtol=1e-15)
        np.testing.assert_allclose(pr['svals'],mat(M),rtol=1e-15)
        if mode in ('mismatch','wrong'):
            np.testing.assert_allclose(pr['xi_phys'],obs(M,beta),atol=0,rtol=0)
    amp = np.linalg.norm(response(pr['svals'],pr['xi_phys'],sigma,lam))

    print(f'M={M} (M^2={M*M:,}), sigma={sigma:.1e}, lam={lam:g}, '
          f'beta={beta:g}, mode={mode}')
    print(f'Relative L2 reconstruction error: {rel_err:.5e}')
    print(f'Absolute L2 reconstruction error: {err_H:.5e}')
    print(f'W2 to continuous true source:    {w2:.5e}')
    print(f'Relative observation residual:    {res:.5e}')
    print(f'Posterior covariance trace:     {po["cov_trace"]:.5e}')
    print(f'L2 spectral projection error:   {np.sqrt(pr["proj_err2"]):.5e}')
    print(f'Discretization discrepancy:     {disc:.5e}')
    print(f'Boundary discrepancy norm:     {phys:.5e}')
    print(f'Boundary discrepancy response: {amp:.5e}')
    return pr, po


def _plot_data(pr, po, plot_max=180):
    """Compute source, posterior mean, error and pointwise std on plot grid."""
    M = pr['M']
    stride = max(1, int(np.ceil(M/plot_max)))
    xy, mu = field(po['mean'], M, stride)
    xx, yy = xy[:,None], xy[None,:]
    f = truth(xx, yy)
    err = np.abs(mu-f)
    std = point_std(po['cov_diag'], M, coords=xy)
    return xy, f, mu, err, std


def _im(ax, xy, z, title, *, cmap='RdBu_r', vmin=None, vmax=None):
    im = ax.imshow(z.T, extent=(xy[0],xy[-1],xy[0],xy[-1]),
                   origin='lower', aspect='equal', interpolation='nearest',
                   cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xlabel(r'$x$',fontsize=LABEL_SIZE)
    ax.set_ylabel(r'$y$',fontsize=LABEL_SIZE)
    ax.set_title(title,fontsize=TITLE_SIZE)
    return im


def plot(pr, po, plot_max=180):
    """A four-panel 2D reconstruction plot with marginal posterior std."""
    xy, f, mu, err, std = _plot_data(pr, po, plot_max)
    L = max(float(np.max(np.abs(f))),float(np.max(np.abs(mu))))
    fig,axs=plt.subplots(2,2,figsize=(9.2,7.8))
    items = [
        (axs[0,0],f,'True source $f^*$', 'RdBu_r',-L,L),
        (axs[0,1],mu,'Posterior mean', 'RdBu_r',-L,L),
        (axs[1,0],err,r'Absolute error $|\mu-f^*|$', 'magma',0,None),
        (axs[1,1],std,'Posterior marginal std', 'viridis',0,None),
    ]
    for ax,z,title,cmap,vmin,vmax in items:
        im = _im(ax,xy,z,title,cmap=cmap,vmin=vmin,vmax=vmax)
        fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04)
    fig.suptitle(fr'Poisson source reconstruction: $\sigma={pr["sigma"]:.0e}$, '
                 fr'$M={pr["M"]}$',fontsize=TITLE_SIZE+1)
    fig.tight_layout()
    return fig


def plot_compare(pr_good, po_good, pr_bad, po_bad, plot_max=180):
    """Compare correct and wrong Dirichlet boundary with common noise."""
    assert pr_good['M']==pr_bad['M']
    assert pr_good['sigma']==pr_bad['sigma']
    np.testing.assert_allclose(pr_good['noise'],pr_bad['noise'])
    xy, f, good, eg, std = _plot_data(pr_good,po_good,plot_max)
    _, _, bad, eb, _ = _plot_data(pr_bad,po_bad,plot_max)
    L = max(np.max(np.abs(f)),np.max(np.abs(good)))
    LB = max(L,np.max(np.abs(bad)))
    fig,axs = plt.subplots(2,3,figsize=(12.8,7.3))
    panels=[
        (axs[0,0],f,'True source', 'RdBu_r',-L,L),
        (axs[0,1],good,'Correct boundary: mean', 'RdBu_r',-L,L),
        (axs[0,2],bad,'Wrong boundary: mean', 'RdBu_r',-LB,LB),
        (axs[1,0],eg,'Correct: absolute error','magma',0,None),
        (axs[1,1],eb,'Wrong: absolute error','magma',0,None),
        (axs[1,2],std,'Posterior marginal std','viridis',0,None),
    ]
    for ax,z,title,cmap,vmin,vmax in panels:
        im=_im(ax,xy,z,title,cmap=cmap,vmin=vmin,vmax=vmax)
        fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04)
    fig.suptitle(fr'Boundary misspecification: $\sigma={pr_good["sigma"]:.0e}$, '
                 fr'$\beta={pr_bad["beta"]}$',fontsize=TITLE_SIZE+1)
    fig.tight_layout()
    return fig


#-------------- main function -------------------
if __name__ == '__main__':
    # Main test. The spectral setting is fast even for several hundred modes
    # in each spatial dimension; increase M for smaller-noise experiments.
    check_conditioning()
    M, sigma, beta = 512, 1e-4, 0.5
    pr, po = run(M=M, sigma=sigma, beta=beta, mode='full')
    pr_bad, po_bad = run(M=M, sigma=sigma, beta=beta,mode='mismatch',
                         noise_std=pr['noise_std'], x_coef=pr['x_true'],
                         proj_err2=pr['proj_err2'])
    # Exact response identity with the SAME white-noise realization.
    np.testing.assert_allclose(
        po_bad['mean']-po['mean'],
        response(pr['svals'],pr_bad['xi_phys'],sigma,1.0),
        rtol=1e-9,atol=1e-12)
    out = Path(__file__).resolve().parent
    fig = plot(pr,po)
    fig.savefig(out/'poisson_recons.pdf',bbox_inches='tight')
    fig.savefig(out/'poisson_recons.png',dpi=200,bbox_inches='tight')
    fig2=plot_compare(pr,po,pr_bad,po_bad)
    fig2.savefig(out/'poisson_boundary_comparison.pdf',bbox_inches='tight')
    fig2.savefig(out/'poisson_boundary_comparison.png',dpi=200,bbox_inches='tight')
    plt.show()
# %%
