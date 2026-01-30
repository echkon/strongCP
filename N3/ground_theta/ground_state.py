import numpy as np
import matplotlib.pyplot as plt
import sys

sys.path.insert(0, "../../")
from source.falqon import FalqonOptimizer
from source.hamiltonian import *

# -----------------------------
# Settings
# -----------------------------
models = [
    {"g2": 2, "marker": "o"},
    {"g2": 5, "marker": "o"},
    {"g2": 8, "marker": "o"},
]

m, w = 0.25, 1.0

# x-axis shown in units of pi: [-2, 4]
thetas = np.linspace(-2, 4, 50)
theta_phys = thetas * np.pi  # radians used in Hamiltonians

# Theory curve domain (dense)
theta_dense = np.linspace(-2*np.pi, 4*np.pi, 1500)
x_dense = theta_dense / np.pi

# --- Theory definition ---
# NOTE: you currently scale by g2. If you want scale by g instead, replace `pref=g2` -> `pref=g`.
def E_n(theta, n, pref):
    return 0.5 * pref * (n + theta/(2*np.pi))**2

def E_vac(theta, pref, n_min=-10, n_max=10):
    ns = np.arange(n_min, n_max + 1)
    E_all = np.vstack([E_n(theta, n, pref) for n in ns])
    return E_all.min(axis=0)

# Colors: assign one per model, consistent across subplots and theory
cmap = plt.get_cmap("tab10")
colors = {cfg["g2"]: cmap(i) for i, cfg in enumerate(models)}

# -----------------------------
# Compute + plot
# -----------------------------
fig, axs = plt.subplots(2, 1, figsize=(5, 7), sharex=True)

for cfg in models:
    g2 = cfg["g2"]
    g = np.sqrt(g2)
    marker = cfg["marker"]
    color = colors[g2]

    E_gs, E_gs_a = [], []

    # compute numerical energies
    for th in theta_phys:
        h = model_3q(m=m, w=w, g=g, theta=th,
                    a0=1/2, a1=-1/2, a2=0.0, b02=-1/2, b12=-1/2)
        h_a = model_3q_a(m=m, w=w, g=g, theta=th,
                        f_a=2, a_val=-th*2,
                        a0=1/2, a1=-1/2, a2=0.0, b02=-1/2, b12=-1/2)

        E_gs.append(FalqonOptimizer(h_cost=h).ground_state_energy)
        E_gs_a.append(FalqonOptimizer(h_cost=h_a).ground_state_energy)

    E_gs = np.array(E_gs)
    E_gs_a = np.array(E_gs_a)

    # Plot numerical curves (same color for each g2)
    axs[0].plot(thetas, E_gs, marker=marker, ms=5, lw=1.5,
                color=color, label=fr"$g^2={g2}$")
    axs[1].plot(thetas, E_gs_a, marker=marker, ms=5, lw=1.5,
                color=color, label=fr"$g^2={g2}$")

    # Theory envelope (same color, dashed)
    pref = g2 
    Ev = E_vac(theta_dense, pref=pref, n_min=-10, n_max=10)
    theory_shift = E_gs_a[0]
    axs[0].plot(x_dense, theory_shift + Ev, lw=2.0, ls="--", color=color, alpha=0.9)

# -----------------------------
# Styling
# -----------------------------
axs[0].set_ylabel("Energy")
axs[1].set_ylabel("Energy")
axs[1].set_xlabel(r"$\theta/\pi$")

axs[0].legend()
axs[0].grid(True)
axs[1].grid(True)

axs[1].set_xlim(-2.1, 4.1)
axs[1].set_xticks([-2, -1, 0, 1, 2, 3, 4])

axs[0].set_ylim(-40.5, -38)
axs[1].set_ylim(-40.5, -38)

axs[0].tick_params(labelsize=14)
axs[1].tick_params(labelsize=14)

plt.tight_layout()
plt.savefig("fig_new_theo.png", dpi=300)
plt.savefig("fig_new_theo.eps")
plt.show()
