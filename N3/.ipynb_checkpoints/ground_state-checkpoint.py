import numpy as np
from qiskit.quantum_info import SparsePauliOp
import matplotlib.pyplot as plt
import sys
import os
from scipy.linalg import eigh
import pickle

# 1. Manually add the project root to the path
# Note: This line relies on __file__, which may not be defined in all
# execution environments (like interactive notebooks).
try:
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
    sys.path.insert(0, PROJECT_ROOT)
except NameError:
    print("Warning: __file__ is not defined. Assuming VQA_diophantine is in the Python path.")
    # Fallback or alternative path logic could be added here if needed

from VQA_diophantine.coop.kernel.falqon import FalqonOptimizer
from VQA_diophantine.falqon.hamiltonian import *

cmap = plt.get_cmap("tab10")

models_parameters = {
    "1": {
        "w": 1,
        "g^2": 0.5,
        "m": 0.25,
        "lambda_val": 40,
        "theta_val":np.pi,
        "times": np.arange(0, 50, 0.04),
        "marker": "o",
        "color":cmap(0)
    },
    "2": {
        "w": 1,
        "g^2": 1,
        "m": 0.25,
        "lambda_val": 40,
        "theta_val":np.pi,
        "times": np.arange(0, 50, 0.04),
        "marker": "o",
        "color":cmap(0)
    },
    "3": {
        "w": 1,
        "g^2": 2,
        "m": 0.25,
        "lambda_val": 40,
        "theta_val":np.pi,
        "times": np.arange(0, 50, 0.04),
        "marker": "o",
        "color":cmap(0)
    }
}

# Parameter Definition
thetas = np.linspace(-2*np.pi, 3*np.pi, 50)

# --- MODIFICATION ---
# Create a figure and a set of subplots
# 2 rows, 1 column. sharex=True links the x-axes.
fig, axs = plt.subplots(2, 1, figsize=(5, 5), sharex=True)
# axs[0] will be the top plot (model)
# axs[1] will be the bottom plot (model_a)
# --- END MODIFICATION ---

for model_name, params in models_parameters.items():
    print(f"--- {model_name} ---")

    final_betas = []
    final_states =[]
    final_energies = []
    ground_states = []
    # --- MODIFICATION ---
    # We need to initialize the list for model_a results as well
    ground_states_a = []
    # --- END MODIFICATION ---
    outlayers = []

    #Getting Parameters
    g_val = np.sqrt(params["g^2"])
    
    for alpha in thetas:

        h_a = model_a(
            m=params["m"],
            w=params["w"],
            g=g_val,
            lambda_val=params["lambda_val"], # Use lambda_ since 'lambda' is reserved
            theta_val=alpha,
            kappa = params["g^2"],
            f_a = 2,
            m_a = np.sqrt(params["g^2"]/2)
        )

        h = model(
            m=params["m"],
            w=params["w"],
            g=g_val,
            lambda_val=params["lambda_val"], # Use lambda_ since 'lambda' is reserved
            theta_val=alpha
        )
    
        # Initialize the optimizer
        opt_a = FalqonOptimizer(h_cost=h_a)
        opt = FalqonOptimizer(h_cost=h)
    
        # Get the true ground state energy and vector for plotting
        en_a = opt_a.ground_state_energy
        en = opt.ground_state_energy

        ground_states_a.append(en_a)
        ground_states.append(en)
    
    print("model", model_name)
    for i, ene in enumerate(ground_states):
        print(thetas[i], ene)

    # --- MODIFICATION ---
    # Plot on the first (top) subplot
    axs[0].plot(thetas, ground_states, label="g^2=" + str(params["g^2"]))
    # Plot on the second (bottom) subplot
    axs[1].plot(thetas, ground_states_a, label="g^2=" + str(params["g^2"]))
    # --- END MODIFICATION ---

# --- MODIFICATION ---
tick_positions = [-2*np.pi, -np.pi, 0, np.pi, 2*np.pi, 3*np.pi]

# 2. Define the string labels for those ticks
# You can use the 'π' character directly.
tick_labels = ['-2π', '-π', '0', 'π', '2π', '3π']

# 3. Apply these to the bottom axis (axs[1])
# Because the axes are shared, this will update the top plot as well.
axs[1].set_xticks(tick_positions)
axs[1].set_xticklabels(tick_labels)

# Configure top plot (model)
axs[0].set_title("Model Ground State Energies")
axs[0].set_ylabel("Energy")
axs[0].legend()
axs[0].grid(True)

# Configure bottom plot (model_a)
axs[1].set_title("Model_a Ground State Energies")
axs[1].set_xlabel("thetas")
axs[1].set_ylabel("Energy")
axs[1].legend()
axs[1].grid(True)

# Use tight_layout to prevent labels from overlapping
plt.tight_layout()

# Save the entire figure with both subplots
plt.savefig("ground_states_subplots.png")