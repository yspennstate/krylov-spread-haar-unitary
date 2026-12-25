"""Figures of the paper.  Run: python figures.py  (about a minute)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from krylov import verblunsky, evolve, mean_position

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
                     "axes.linewidth": 0.7, "legend.frameon": False, "pdf.fonttype": 42})
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "fig")
os.makedirs(out, exist_ok=True)
PLATEAU = 0.3762          # Medina-Guerra, Gornyi and Gefen


def curve_figure():
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    tau = np.linspace(0, 1, 100)
    ax.plot(tau, tau, color="0.55", lw=0.8, ls=(0, (1, 2)))
    ax.plot(tau, tau - tau ** 2, color="0.55", lw=0.8, ls=(0, (1, 2)))
    ax.axhline(PLATEAU, color="black", lw=0.8, ls=(0, (6, 4)))
    styles = {50: ((0, (4, 2)), "0.45", 4000), 100: ((0, (1, 1)), "0.25", 2000), 400: ("-", "black", 300)}
    rng = np.random.default_rng(2)
    for N, (ls, col, samples) in styles.items():
        times = np.unique(np.round(np.linspace(0, 3 * N, 121)).astype(int))
        res = mean_position(verblunsky(N, samples, rng), times)
        ax.plot(times / N, res[:, 0], ls=ls, color=col, lw=1.1, label=r"$N=%d$" % N)
        i = np.argmax(res[:, 0])
        print("N=%d samples=%d  max %.4f +- %.4f at tau=%.3f   last %.4f +- %.4f"
              % (N, samples, res[i, 0], res[i, 1], times[i] / N, res[-1, 0], res[-1, 1]))
        for x in (0.25, 0.5, 0.75, 1.0, 1.5, 3.0):
            j = np.argmin(np.abs(times - x * N))
            print("     c(%.2f) = %.4f +- %.4f" % (times[j] / N, res[j, 0], res[j, 1]))
    ax.text(0.62, 0.66, r"$\tau$", fontsize=10)
    ax.text(0.93, 0.02, r"$\tau-\tau^2$", fontsize=10)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 0.75)
    ax.set_xlabel(r"$\tau=t/N$")
    ax.set_ylabel(r"$\mathbb{E}\,C(t)/N$")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "curve.pdf"))


def position_figure():
    N, samples = 200, 1500
    rng = np.random.default_rng(3)
    taus = [0.25, 0.5, 0.75, 1.5]
    styles = [("-", "black"), ((0, (5, 2)), "black"), ((0, (1, 1)), "black"), ("-", "0.6")]
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    grid = np.arange(N) / N
    for (_, v), tau, (ls, col) in zip(evolve(verblunsky(N, samples, rng), [int(x * N) for x in taus]), taus, styles):
        prob = (np.abs(v) ** 2).mean(axis=1)
        ax.step(np.append(grid, 1.0), np.append(np.cumsum(prob), 1.0), where="post", ls=ls, color=col,
                lw=1.1, label=r"$\tau=%g$" % tau)
        if tau < 1:
            print("tau=%g  mass at u=tau %.4f  (1-tau = %.4f)" % (tau, prob[int(tau * N)], 1 - tau))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"$u=k/N$")
    ax.set_ylabel(r"$\mathbb{P}(\mathrm{position}\leq uN)$")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "position.pdf"))


if __name__ == "__main__":
    curve_figure()
    position_figure()
