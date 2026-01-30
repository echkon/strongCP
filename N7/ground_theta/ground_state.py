import numpy as np
import matplotlib.pyplot as plt
import sys

sys.path.insert(0, "../../")
from source.falqon import FalqonOptimizer
from source.hamiltonian import *

# -----------------------------
# Plot style
# -----------------------------
markers = ["o", "v", "^"]
colors  = ["#1f77b4", "#ff7f0e", "#2ca02c"]  # consistent per mode

models_parameters = {
    "1": {"w": 1, "g^2": 2, "m": 0.25, "lambda_val": 40, "times": np.arange(0, 10, 0.001)},
    "2": {"w": 1, "g^2": 5, "m": 0.25, "lambda_val": 40, "times": np.arange(0, 10, 0.001)},
    "3": {"w": 1, "g^2": 8, "m": 0.25, "lambda_val": 40, "times": np.arange(0, 10, 0.001)},
}

# x-axis shown in units of pi (then converted to radians for Hamiltonian)
thetas = np.linspace(-2, 4, 50)
theta_phys = thetas * np.pi

# Dense grid for smooth theory lines (same domain)
theta_dense = np.linspace(-2*np.pi, 4*np.pi, 1500)
x_dense = theta_dense / np.pi

# -----------------------------
# Theory: envelope E_vac(theta)
# -----------------------------
def E_n(theta, n, g):
    return 0.5 * 2*g * (n + theta/(2*np.pi))**2

def E_vac(theta, g, n_min=-20, n_max=20):
    ns = np.arange(n_min, n_max + 1)
    E_all = np.vstack([E_n(theta, n, g) for n in ns])
    return E_all.min(axis=0)

# -----------------------------
# Compute + plot
# -----------------------------
fig, axs = plt.subplots(2, 1, figsize=(5, 7.2), sharex=True)

for k in sorted(models_parameters.keys(), key=int):
    params = models_parameters[k]
    idx = int(k) - 1

    g2 = params["g^2"]
    g_val = np.sqrt(g2)

    print(f"--- model {k} (g^2={g2}) ---")

    ground_states = []
    ground_states_a = []

    for th in theta_phys:
        h = model_7(
            m=params["m"], w=params["w"], g=g_val,
            lam=params["lambda_val"], theta=th
        )
        h_a = model_7a(
            m=params["m"], w=params["w"], g=g_val,
            lam=params["lambda_val"], theta=th, f_a=2
        )

        opt = FalqonOptimizer(h_cost=h)
        opt_a = FalqonOptimizer(h_cost=h_a)

        ground_states.append(opt.ground_state_energy)
        ground_states_a.append(opt_a.ground_state_energy)

    ground_states = np.array(ground_states)
    ground_states_a = np.array(ground_states_a)

    # Numerical curves
    axs[0].plot(
        thetas, ground_states,
        color=colors[idx], marker=markers[idx], markersize=5, linewidth=1.5,
        label=fr"$g^2={g2}$"
    )
    axs[1].plot(
        thetas, ground_states_a,
        color=colors[idx], marker=markers[idx], markersize=5, linewidth=1.5
    )

    # --- Theoretical envelope (same color, dashed) ---
    shift = ground_states_a[0]
    E_vac_dense = E_vac(theta_dense, g2, n_min=-10, n_max=10)
    axs[0].plot(
        x_dense, shift + E_vac_dense,
        color=colors[idx], linestyle="--", linewidth=2.0, alpha=0.9
    )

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

axs[0].set_ylim(79, 83)
axs[1].set_ylim(79, 83)

axs[0].tick_params(labelsize=14)
axs[1].tick_params(labelsize=14)

plt.tight_layout()
plt.savefig("fig_new_with_theory.png", dpi=300)
plt.savefig("fig_new_with_theory.eps")
plt.show()
