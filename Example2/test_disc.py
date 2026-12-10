# %%
"""Discretization-only nonlocal diffusion experiment (Theorem 4.2).

No missing output and no physical discrepancy. The fixed continuous problem is
  (Tf)_k(x) = int_0^1 f(s)[u_k(x+s)+u_k(x-s)-2u_k(x)] ds.
Data are projected from this continuous forward model, whereas the working
inverse model uses T_{n,J}=Q_J T|_{X_n}; xi_{n,J}=Q_J T(I-P_n)f_true.

The *same* continuous exploration density rho(ds)=w(s)ds is approximated on
all parameter meshes. The density is defined by the fixed Gaussian-bump probes.
Orthonormal cell coefficients and iid N(0,1) white-noise coefficients are used.

Outputs three publication figures, two optional reconstructions, and a CSV.
Theorem condition: ||xi_{n,J}||/alpha_sigma^(1/4) -> 0, h -> 0, lambda bounded.
Finite plots diagnose the trend, not an asymptotic proof.
"""

import csv
from math import lcm
import numpy as np
import matplotlib.pyplot as plt

from nonlocal_prob import probes, g, mat, src, truth, wn, values
from bayes_post import compute_posterior, response, w2_dirac

plt.rcParams["text.usetex"] = True  # fast, self-contained math rendering

TITLE_SIZE = 15
LABEL_SIZE = 14
LEGEND_SIZE = 12
MARKER_SIZE = 4
LINE_WIDTH = 1.5

# (noise level, parameter dimension n, per-probe output dimension J)
RECON_CASES = ((1e-2, 512, 160), (1e-4, 1024, 200))


def lam_rule(sigma, q=0.):
    """Code exponent q=2p in lambda_sigma=sigma^(2p)."""
    return float(sigma)**float(q)


def _quad(n, order=12):
    """Composite Gaussian quadrature on the n parameter cells in [0,1]."""
    from numpy.polynomial.legendre import leggauss
    z, wt = leggauss(order)
    ds = 1.0/n
    s = (np.arange(n)[:, None] + (z[None, :]+1)/2)*ds
    w = np.broadcast_to(wt[None, :]*ds/2, s.shape)
    return s, w


class Rho:
    """A fixed numerical approximation to the continuous exploration density.

    w(s)=normalizer^{-1} average_k int_0^1 |g[u_k](x,s)| dx.
    All n,J schedules use one fixed probe set and one fixed normalizer.
    """
    def __init__(self, par, x_count=128, norm_cells=96, norm_order=8):
        self.par = par
        self.x = (np.arange(int(x_count))+.5)/x_count
        self.Z = 1.0
        sn, sw = _quad(int(norm_cells), int(norm_order))
        self.Z = float(np.sum(sw.ravel()*self.raw(sn.ravel())))
        if not np.isfinite(self.Z) or self.Z <= 0:
            raise ValueError('Invalid exploration measure normalization')

    def raw(self, s, block=64):
        arr = np.asarray(s, dtype=float)
        ss = arr.reshape(-1)
        res = np.empty(ss.size)
        for j in range(0, ss.size, block):
            sub = ss[j:j+block]
            # g returns (N, number of x points, number of s points).
            res[j:j+block] = np.mean(np.abs(g(self.x, sub, self.par)), axis=(0, 1))
        return res.reshape(arr.shape)

    def __call__(self, s):
        return self.raw(s)/self.Z

    def project(self, f, n, order=12):
        """True L2(rho) projection of f into normalized piecewise constants.

        phi_i=1_{I_i}/sqrt(mass_i), mass_i=int_{I_i} w(s) ds.
        Returns cell-averaged density for mat(), projection coeffs, and err^2.
        """
        s, wt = _quad(n, order)
        w_s = self(s)
        f_s = np.asarray(f(s), dtype=float)
        mass = np.sum(wt*w_s, axis=1)
        if np.any(mass <= 0):
            raise ValueError('Non-positive exploration mass')
        x_true = np.sum(wt*w_s*f_s, axis=1)/np.sqrt(mass)
        f2 = float(np.sum(wt*w_s*f_s**2))
        err2 = max(0.0, f2-float(x_true@x_true))
        # normalized fixed rho; relative quadrature error affects this by ~1e-5.
        return mass*n, x_true, err2


def run(sigmas=None, schedules=None, q=0., seed=2026,
        probe_seed=121119, N=30, op_order=10,
        rho_x=256, rho_order=12, data_cells=80, data_order=10,
        recon_out=None, recon_cases=RECON_CASES,
        max_master_size=200_000, verify=True):
    """Three mesh schedules with one continuous rho and coupled white noise.
    schedules maps each name to a list of (n,J) pairs, one per sigma.
    n is parameter cells; J is output cells per probe. N is fixed at 30.
    Returns records with individual and expected RMS reconstruction / W2 errors.
    """
    if sigmas is None:
        sigmas = 10.**(-np.arange(2, 8, dtype=float))
    if schedules is None:
        schedules = {
            'refined': [(16, 12), (32, 16), (64, 24), (128, 32), (256, 48), (512, 64)],
            'fixed32': [(32, 16)]*len(sigmas),
            'fixed16': [(16, 12)]*len(sigmas),
        }
    sigmas = tuple(map(float, sigmas))
    schedules = {name: [(int(n), int(J)) for n, J in pairs]
                 for name, pairs in schedules.items()}
    if not sigmas or len(set(sigmas)) != len(sigmas) or any(s <= 0 for s in sigmas):
        raise ValueError('Require distinct positive noise levels')
    if not schedules or any(len(v) != len(sigmas) for v in schedules.values()):
        raise ValueError('Each mesh schedule must have one (n,J) pair per sigma')
    if any(n < 1 or J < 1 for sched in schedules.values() for n,J in sched):
        raise ValueError('All dimensions must be positive')
    if q >= 2. or not np.isfinite(q):
        raise ValueError('Need q<2 for alpha_sigma -> 0')

    all_Js = [J for sched in schedules.values() for _,J in sched]
    if recon_out is not None:
        all_Js += [int(J) for _,_,J in recon_cases]
    Jmaster = lcm(*all_Js)
    if Jmaster > max_master_size:
        raise ValueError(f'White-noise master grid J={Jmaster} exceeds maximum')

    par = probes(N=N, seed=probe_seed)
    rho = Rho(par, x_count=rho_x)
    master = np.random.default_rng(seed).standard_normal((N, Jmaster))
    print(f'Fixed continuous rho, Z={rho.Z:.8g}; N={N}, master J={Jmaster}', flush=True)

    cache = {}
    rows = []

    def setup(n, J):
        key = (n,J)
        if key in cache:
            return cache[key]
        print(f'  assembling n={n}, J={J}, m={N*J}', flush=True)
        z = wn(J, master)
        w, x_true, err2 = rho.project(truth, n, order=rho_order)
        A = mat(n, J, par, w=w, order_x=op_order)
        b_clean = src(truth, J, par, cells=data_cells, order_s=data_order,
                      order_x=op_order)
        xi_disc = b_clean-A@x_true
        base = dict(A=A, b_clean=b_clean, x_true=x_true, proj_err2=err2,
                    xi_disc=xi_disc, xi_phys=np.zeros(N*J),
                    w=w, s=(np.arange(n)+.5)/n, ds=1/n,
                    J=J, n=n, N=N, sigma=1., noise=z,
                    b=b_clean+z)
        print('  computing SVD...', flush=True)
        svd = np.linalg.svd(A, full_matrices=False)
        if verify:
            np.testing.assert_allclose(A@x_true+xi_disc,b_clean,atol=1e-11)
            np.testing.assert_allclose(np.sum(w)/n,1.,rtol=4e-3)
        cache[key] = (base,svd,z)
        return cache[key]

    def calculate(sigma, n, J):
        base, svd, z = setup(n,J)
        lam = lam_rule(sigma,q)
        alpha = sigma*sigma/lam
        pr = dict(base,sigma=sigma,noise=sigma*z,b=base['b_clean']+sigma*z)
        post = compute_posterior(pr,lam,svd=svd)
        mu = post['mean']
        if verify:
            np.testing.assert_allclose(np.sum(post['cov_diag']),
                                       post['cov_trace'], rtol=1e-9, atol=1e-12)
        x_true = base['x_true']
        e2 = float(base['proj_err2'])
        err_H = float(np.sqrt(np.linalg.norm(mu-x_true)**2+e2))
        # Exact RMS over Gaussian white noise, avoiding Monte Carlo.
        mu_det = response(svd,base['b_clean'],sigma,lam)
        s = svd[1]
        den = s**4+alpha
        noise_var = float(sigma**2*np.sum(s**6/den**2))
        err_rms = float(np.sqrt(np.linalg.norm(mu_det-x_true)**2+e2+noise_var))
        w2_rms = float(np.sqrt(err_rms**2+post['cov_trace']))
        disc_amp = float(np.linalg.norm(response(svd,base['xi_disc'],sigma,lam)))
        xi_norm = float(np.linalg.norm(base['xi_disc']))
        if verify:
            np.testing.assert_allclose(w2_dirac(post,x_true,e2)**2,
                                       err_H**2+post['cov_trace'],
                                       rtol=1e-10, atol=1e-12)
        result = dict(sigma=sigma,scheme='',n=n,J=J,m=N*J,
                      N=N,q=q,alpha=alpha,xi_h=xi_norm,
                      xi_ratio=xi_norm/alpha**.25,disc_amp=disc_amp,
                      err_H=err_H,err_rms=err_rms,
                      w2_cont=w2_dirac(post,x_true,e2),w2_rms=w2_rms,
                      proj_err=np.sqrt(e2),trQ=post['cov_trace'],
                      noise_var=noise_var,mean_norm=np.linalg.norm(mu))
        return result,post,base

    for i,sigma in enumerate(sigmas):
        for name,meshes in schedules.items():
            n,J = meshes[i]
            row,_,_ = calculate(sigma,n,J)
            row['scheme']=name
            rows.append(row)
        print(f'sigma={sigma:.0e}: '+', '.join(
            f'{name} (n={meshes[i][0]},J={meshes[i][1]})' for name,meshes in schedules.items()
        ), flush=True)

    if recon_out is not None:
        for sigma,n,J in recon_cases:
            sigma,n,J = float(sigma),int(n),int(J)
            _,post,base = calculate(sigma,n,J)
            recon_out[(sigma,n,J)] = dict(
                sigma=sigma,n=n,J=J,mean=post['mean'].copy(),
                var_diag=post['cov_diag'].copy(),w=base['w'].copy(),
                cov_trace=post['cov_trace'],proj_err2=base['proj_err2'])
            print(f'Reconstruction prepared sigma={sigma:.0e}, n={n}, J={J}',flush=True)
    return rows


"""Three separate 5x4 publication figures; sigma decreases left-to-right."""
def plot(rows):
    names = list(dict.fromkeys(r['scheme'] for r in rows))
    styles = {
        'refined': dict(color='tab:purple',marker='o',label='refined mesh'),
        'fixed32': dict(color='tab:green',marker='s',label=r'fixed mesh $n=256$'),
        'fixed16': dict(color='tab:red',marker='D',label=r'fixed mesh $n=128$'),
    }
    for name in names:
        if name not in styles:
            styles[name]=dict(color='tab:gray',marker='^',label=name)
    settings = (
        ('xi_ratio','Discretization condition',
         r'$\|\xi_{h}\|_{\mathcal{Y}}/\alpha_\sigma^{1/4}$'),
        ('err_H','Reconstruction error',
         r'$\|\mu_{1,h}-f^*\|_{\mathcal{X}}$'),
        ('w2_cont','Posterior convergence',
         r'$W_2(\pi_{1,h},\delta_{f^*})$'),
    )
    figs=[]
    for key,title,ylabel in settings:
        fig,ax=plt.subplots(figsize=(5,4))
        for name in names:
            rr=sorted((r for r in rows if r['scheme']==name),
                      key=lambda r:r['sigma'],reverse=True)
            style=styles[name]
            ax.loglog([r['sigma'] for r in rr],[r[key] for r in rr],
                      '-',color=style['color'],marker=style['marker'],
                      markersize=MARKER_SIZE,linewidth=LINE_WIDTH,
                      label=style['label'])
        ax.set_title(title,fontsize=TITLE_SIZE)
        ax.set_xlabel(r'$\sigma$',fontsize=LABEL_SIZE)
        ax.set_ylabel(ylabel,fontsize=LABEL_SIZE)
        ax.invert_xaxis()
        ax.grid(True,which='both',alpha=.15)
        ax.legend(fontsize=LEGEND_SIZE,loc='best')
        fig.tight_layout()
        figs.append(fig)
    return figs


def plot_recon(recon,cases=RECON_CASES):
    """True function, posterior mean, and pointwise +-2 std in L2(rho)."""
    figs=[]
    sd=np.linspace(0.,1.,1201)
    for sigma,n,J in cases:
        key=(float(sigma),int(n),int(J))
        d=recon[key]
        mean=values(d['mean'],d['w'])
        std=values(np.sqrt(np.maximum(d['var_diag'],0)),d['w'])
        edges=np.linspace(0.,1.,n+1)
        xs=np.repeat(edges,2)[1:-1]
        mu_step=np.repeat(mean,2)
        low=np.repeat(mean-2*std,2)
        high=np.repeat(mean+2*std,2)
        fig,ax=plt.subplots(figsize=(5,4))
        ax.plot(sd,truth(sd),'k--',lw=1.7,label='true kernel',zorder=3)
        ax.plot(xs,mu_step,color='tab:blue',lw=1.5,
                label='posterior mean',zorder=2)
        ax.fill_between(xs,low,high,alpha=.20,
                        color='tab:blue',label=r'$\pm2$ marginal std',zorder=1)
        exp=int(round(-np.log10(sigma)))
        ax.set_title(rf'Reconstruction: $\sigma=10^{{-{exp}}}$, $n={n}$',
                     fontsize=TITLE_SIZE)
        ax.set_xlabel(r'$s$',fontsize=LABEL_SIZE)
        ax.set_ylabel(r'$f(s)$',fontsize=LABEL_SIZE)
        ax.set_xlim(0.,1.)
        ax.grid(alpha=.1)
        # Put the legend below the axes so it never hides the kernel peaks.
        ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.13),
                  ncol=3,fontsize=10,frameon=False)
        fig.tight_layout()
        figs.append(fig)
    return figs


def save(rows,path='disc_nonlocal.csv'):
    if not rows:
        raise ValueError('Empty rows')
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    sigmas=10.**(-np.arange(2,8,dtype=float))
    schedules={
        'refined': [(64,40),(128,80),(256,120),(512,160),(1024,200), [2048,240]],
        'fixed32': [(256,120)]*len(sigmas),
        'fixed16': [(128,80)]*len(sigmas),
    }
    recon={}
    rows=run(sigmas,schedules,q=0.,seed=2026,probe_seed=121119,
             recon_out=recon)
    save(rows)
    figs=plot(rows)
    for fig,name in zip(figs,('disc_condition','disc_reconstruction','disc_w2')):
        fig.savefig(f'{name}_nonlocal.pdf',bbox_inches='tight')
        fig.savefig(f'{name}_nonlocal.png',dpi=200,bbox_inches='tight')
    for fig,(sigma,n,J) in zip(plot_recon(recon),RECON_CASES):
        exp=int(round(-np.log10(sigma)))
        name=f'recon_1e-{exp}_n{n}_J{J}'
        fig.savefig(name+'.pdf',bbox_inches='tight')
        fig.savefig(name+'.png',dpi=200,bbox_inches='tight')
    plt.show()
# %%
