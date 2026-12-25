"""Numerical checks quoted in the paper.  Run: python check.py  (or check.py model, H, plateau, overlap)."""
import sys
import numpy as np
from krylov import verblunsky, evolve, mean_position


def haar(N, rng):
    q, r = np.linalg.qr((rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2))
    d = np.diag(r)
    return q * (d / np.abs(d))


def check_model(rng):
    """The product formula against direct Gram-Schmidt on a Haar matrix, N = 8 (means only)."""
    N, samples, times = 8, 20000, [3, 8, 20]
    direct = np.zeros(len(times))
    square = np.zeros(len(times))
    for _ in range(samples):
        U = haar(N, rng)
        v = np.eye(N)[:, 0].astype(complex)
        krylov = []
        for _ in range(N):
            krylov.append(v)
            v = U @ v
        Q, _ = np.linalg.qr(np.array(krylov).T)
        for i, t in enumerate(times):
            w = np.linalg.matrix_power(U, t)[:, 0]
            value = np.arange(N) @ np.abs(Q.conj().T @ w) ** 2 / N
            direct[i] += value
            square[i] += value ** 2
    model = mean_position(verblunsky(N, samples, rng), times)
    mean = direct / samples
    print("N=8, t=3,8,20   direct ", np.round(mean, 4), " s.e.", np.round(np.sqrt((square / samples - mean ** 2) / samples), 4))
    print("                product", np.round(model[:, 0], 4), " s.e.", np.round(model[:, 1], 4))


def sde_H(u, Lam, rng, paths=40000, steps=600, window=400):
    """H(u, Lam) from the diffusion, with the initial value taken from a CUE of size `window`."""
    M = window
    lam = Lam * (1 - u)
    r = np.exp(-lam / (2 * M))
    g = r * np.exp(2j * np.pi * rng.random(paths))
    for j in range(M - 2, -1, -1):
        a = np.sqrt(1 - rng.random(paths) ** (1.0 / (M - 1 - j))) * np.exp(2j * np.pi * rng.random(paths))
        g = r * (a + g) / (1 + np.conj(a) * g)
    x = np.abs(g) ** 2
    z = np.sqrt(x).astype(complex)
    ds = u / steps
    action = np.zeros(paths)
    for i in range(steps):
        q = 1 - u + i * ds
        X = np.abs(z) ** 2
        action += X / (1 - X) * ds
        dW = np.sqrt(ds / 2) * (rng.standard_normal(paths) + 1j * rng.standard_normal(paths))
        z = z + (dW - z ** 2 * np.conj(dW)) / np.sqrt(q) - z * (1 / q + Lam / 2) * ds
        big = np.abs(z) > 0.9995
        z[big] *= 0.9995 / np.abs(z[big])
    val = np.exp(-Lam * action) / (1 - x)
    return np.exp(-Lam * u) * val.mean(), np.exp(-Lam * u) * val.std() / np.sqrt(paths)


def finite_H(u, Lam, N, rng, paths=100000):
    """E |G_m|^2 at finite N, m = floor(u N), from the Verblunsky recursion."""
    r = np.exp(-Lam / (2 * N))
    m = int(u * N)
    g = r * np.exp(2j * np.pi * rng.random(paths))
    logprod = np.zeros(paths)
    for j in range(N - 2, -1, -1):
        a = np.sqrt(1 - rng.random(paths) ** (1.0 / (N - 1 - j))) * np.exp(2j * np.pi * rng.random(paths))
        den = 1 + np.conj(a) * g
        if j < m:
            logprod += np.log((1 - np.abs(a) ** 2) / np.abs(den) ** 2)
        g = r * (a + g) / den
    val = r ** (2 * m) * np.exp(logprod) / np.abs(1 - g) ** 2
    return val.mean(), val.std() / np.sqrt(paths)


def check_plateau(rng, N=100, samples=200):
    """Sum over |t| <= 6N of |E C(t)/N - P_N|^2 against the bound N/4, and E C(-1)."""
    times = np.arange(-6 * N, 6 * N + 1)
    u = np.arange(N) / N
    curve = np.zeros(times.size)
    plateau = 0.0
    variance = 0.0
    for _ in range(samples):
        U = haar(N, rng)
        v = np.eye(N)[:, 0].astype(complex)
        basis = [v]
        for _ in range(N - 1):               # Arnoldi, two passes of Gram-Schmidt
            v = U @ v
            B = np.array(basis).T
            for _ in range(2):
                v = v - B @ (B.conj().T @ v)
            v = v / np.linalg.norm(v)
            basis.append(v)
        B = np.array(basis).T
        lam, vec = np.linalg.eig(U)
        vec, _ = np.linalg.qr(vec)           # columns stay eigenvectors: the spectrum is simple
        c = (B.conj().T @ vec) * (vec.conj().T @ B[:, 0])
        curve += np.abs(np.exp(1j * np.outer(times, np.angle(lam))) @ c.T) ** 2 @ u
        plateau += u @ (np.abs(c) ** 2).sum(axis=1)
        w = (np.abs(c) ** 2).sum(axis=0)     # spectral weights of psi
        variance += np.sum((u ** 2) @ np.abs(c) ** 2 - (u @ np.abs(c) ** 2) ** 2 / w)
    curve /= samples
    plateau /= samples
    variance /= samples
    print("N=%d  P_N = %.4f   sum |dev|^2 = %.4f   N V = %.4f   bound N/4 = %.1f"
          % (N, plateau, ((curve - plateau) ** 2).sum(), N * variance, N / 4))
    print("E C(-1) = %.2f   (exact %.2f)" % (curve[times == -1][0] * N, (N - 1) / 2))


def check_overlap(rng):
    """Largest (N+1) E|a_m(-j)|^2 over m and 1 <= j <= 3N, the quantity of the first open problem."""
    for N, samples in ((4, 20000), (10, 8000), (24, 2000)):
        times = -np.arange(1, 3 * N + 1)
        total = np.zeros((times.size, N))
        square = np.zeros((times.size, N))
        for _ in range(samples):
            U = haar(N, rng)
            basis = np.zeros((N, N), dtype=complex)
            basis[0, 0] = 1
            for k in range(1, N):
                v = U @ basis[:, k - 1]
                for _ in range(2):
                    v = v - basis[:, :k] @ (basis[:, :k].conj().T @ v)
                basis[:, k] = v / np.linalg.norm(v)
            w = np.eye(N)[:, 0].astype(complex)
            for i in range(times.size):
                w = U.conj().T @ w
                p = (N + 1) * np.abs(basis.conj().T @ w) ** 2
                total[i] += p
                square[i] += p ** 2
        mean = total / samples
        i, m = np.unravel_index(np.argmax(mean), mean.shape)
        se = np.sqrt((square[i, m] / samples - mean[i, m] ** 2) / samples)
        print("N=%d  max (N+1) E|a_m(-j)|^2 = %.3f +- %.3f  at m=%d, j=%d" % (N, mean[i, m], se, m, i + 1), flush=True)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    rng = np.random.default_rng(1)
    if part in ("model", "all"):
        check_model(rng)
    if part in ("H", "all"):
        print("H(1/2,2) diffusion  %.4f +- %.4f" % sde_H(0.5, 2.0, rng), flush=True)
        print("H(1/2,2) N=400      %.4f +- %.4f" % finite_H(0.5, 2.0, 400, rng), flush=True)
    if part in ("plateau", "all"):
        check_plateau(rng)
    if part in ("overlap", "all"):
        check_overlap(rng)
