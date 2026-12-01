"""
S9 - Low-Rank Latent Factor Analysis (LFA) adversary.

Latent Gaussian model with K << n shared factors z ~ N(0, I_K) and independent noise e_j ~ N(0, psi_j):
    s_j* = mu_j + (z @ Lambda.T)_j + e_j,     x_j = I[s_j* < 0].
1. Sigma is the latent correlation matrix of the dichotomised-Gaussian adversary S6: for every pair, Sigma_jl solves
       P(g_j > a_j, g_l > a_l) = (1 - <Z_j> - <Z_l> + <Z_j Z_l>) / 4,   a_j = Phi^{-1}((1 + <Z_j>) / 2).
2. Sigma is approximated by its top-K eigenpairs, Lambda_jk = v_{j,k} sqrt(lambda_k), psi_j = max(1 - sum_k Lambda_jk^2, eps).
3. Thresholds mu_j = a_j * sqrt(sum_k Lambda_jk^2 + psi_j) reproduce <Z_j> exactly.
For K = n the model reduces to S6; for K < n the pair correlators are reproduced up to the rank-K truncation.

Usage: spoof_s9(n, N, angles, rng, out_path)
"""
import math
import numpy as np
from scipy.special import ndtr, ndtri

from common import parse_angles, one_two_body, write_samples

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def _bvn_density(a, b, r):
    q = 1.0 - r * r
    return np.exp(-(a * a - 2.0 * r * a * b + b * b) / (2.0 * q)) / (2.0 * math.pi * np.sqrt(q))


def latent_gaussian_correlation(T1, T2, tol=1e-12, maxit=100):
    """Thresholds a (n,) and correlation matrix Sigma (n, n) of g ~ N(0, Sigma) such that x_j = [g_j > a_j]
       reproduces <Z_j> and <Z_j Z_l>. For every pair: Newton with bracketing on
       P(rho) = P(0) + int_0^rho phi_2(a_j, a_l; r) dr  (Gauss-Legendre quadrature)."""
    n = T1.size
    a = ndtri(np.clip(0.5 * (1.0 + T1), 1e-12, 1.0 - 1e-12))
    j, l = np.triu_indices(n, 1)
    aj, al = a[j], a[l]
    target = 0.25 * (1.0 - T1[j] - T1[l] + T2[j, l]) - (1.0 - ndtr(aj)) * (1.0 - ndtr(al))
    lo, hi, rho = np.full(j.size, -0.999), np.full(j.size, 0.999), np.zeros(j.size)
    for _ in range(maxit):
        r = 0.5 * rho[:, None] * (_GL_X + 1.0)
        F = 0.5 * rho * (_bvn_density(aj[:, None], al[:, None], r) @ _GL_W) - target
        lo = np.where(F < 0, rho, lo)
        hi = np.where(F > 0, rho, hi)
        new = rho - F / _bvn_density(aj, al, rho)
        out = ~((new > lo) & (new < hi))
        new[out] = 0.5 * (lo[out] + hi[out])
        done = np.max(np.abs(new - rho)) < tol
        rho = new
        if done:
            break
    Sigma = np.eye(n)
    Sigma[j, l] = Sigma[l, j] = rho
    return a, Sigma


def fit_s9(n, T1, T2, K=None):
    """Low-rank loadings Lambda, noise variances psi and thresholds mu."""
    K = min(int(np.ceil(np.sqrt(n))) if K is None else K, n)
    a, Sigma = latent_gaussian_correlation(T1, T2)
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    idx = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
    top_k = max(1, min(K, int(np.sum(eigvals > 1e-8))))
    Lambda = (eigvecs[:, :top_k] * np.sqrt(np.maximum(eigvals[:top_k], 1e-8))[None, :]).astype(np.float32)
    fitted_diag = np.sum(Lambda.astype(np.float64) ** 2, axis=1)
    psi = np.maximum(1.0 - fitted_diag, 1e-4)
    # x_j = 1  <=>  s_j* < 0  <=>  -(Lambda z + e)_j / std_j > mu_j / std_j, so mu_j / std_j = a_j
    mu = (a * np.sqrt(fitted_diag + psi)).astype(np.float32)
    return dict(Lambda=Lambda, psi=psi.astype(np.float32), mu=mu)


def _sample(size, rng, Lambda, psi, mu):
    z = rng.standard_normal((size, Lambda.shape[1]), dtype=np.float32)
    e = rng.standard_normal((size, mu.size), dtype=np.float32) * np.sqrt(psi)[None, :]
    return (mu[None, :] + z @ Lambda.T + e) < 0


def spoof_s9(n, N, angles, rng, out_path, K=None, chunk=1 << 20):
    """Writes N bit strings of adversary S9 to out_path (K latent factors, default ceil(sqrt(n)))."""
    T1, T2 = one_two_body(*parse_angles(n, angles))
    fit = fit_s9(n, T1, T2, K)
    write_samples(out_path, N, n, lambda size: _sample(size, rng, **fit), chunk)
