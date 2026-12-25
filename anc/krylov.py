"""Krylov position of a Haar random unitary through its Verblunsky coefficients.

The coefficients alpha_k are independent and rotation invariant, |alpha_k|^2 is Beta(1, N-1-k)
and |alpha_{N-1}| = 1.  In the Krylov basis U is the product Xi_0 Xi_1 ... Xi_{N-1}, where Xi_k
acts on the coordinates (k, k+1) by [[conj(alpha_k), rho_k], [rho_k, -alpha_k]] and Xi_{N-1}
multiplies the last coordinate by conj(alpha_{N-1}).
"""
import numpy as np


def verblunsky(N, samples, rng):
    """Array (N, samples) of Verblunsky coefficients of Haar unitaries of size N."""
    modulus2 = np.ones((N, samples))
    for k in range(N - 1):
        modulus2[k] = 1.0 - rng.random(samples) ** (1.0 / (N - 1 - k))
    return np.sqrt(modulus2) * np.exp(2j * np.pi * rng.random((N, samples)))


def evolve(alpha, times):
    """Yield (t, v) with v of shape (N, samples), v[k] = <e_k, U^t psi>, for t in sorted times."""
    N, samples = alpha.shape
    rho = np.sqrt(np.clip(1.0 - np.abs(alpha) ** 2, 0.0, None))
    v = np.zeros((N, samples), dtype=complex)
    v[0] = 1.0
    t = 0
    for target in times:
        while t < target:
            top = min(t + 1, N - 1)          # v is supported on coordinates 0..t
            if top == N - 1:
                v[N - 1] *= np.conj(alpha[N - 1])
            for k in range(min(top, N - 2), -1, -1):
                a, b = v[k].copy(), v[k + 1]
                v[k] = np.conj(alpha[k]) * a + rho[k] * b
                v[k + 1] = rho[k] * a - alpha[k] * b
            t += 1
        yield target, v


def mean_position(alpha, times):
    """E C(t)/N and its standard error at the given times."""
    N = alpha.shape[0]
    u = np.arange(N) / N
    out = []
    for _, v in evolve(alpha, times):
        c = u @ np.abs(v) ** 2
        out.append((c.mean(), c.std() / np.sqrt(c.size)))
    return np.array(out)
