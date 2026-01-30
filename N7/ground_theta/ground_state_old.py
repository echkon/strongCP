import numpy as np
from qiskit.quantum_info import SparsePauliOp
import matplotlib.pyplot as plt
import sys
import os
from scipy.linalg import eigh
import pickle

sys.path.insert(0, '../../')

from source.falqon import FalqonOptimizer
from source.hamiltonian import *

cmap = plt.get_cmap("tab10")

models_parameters = {
    "1": {
        "w": 1,
        "g^2": 1,
        "m": 0.25,
        "lambda_val": 40,
        "times": np.arange(0, 10, 0.001),
        "marker": "o",
        "color":cmap(0)
    },
    "2": {
        "w": 1,
        "g^2": 2,
        "m": 0.25,
        "lambda_val": 40,
        "times": np.arange(0, 10, 0.001),
        "marker": "o",
        "color":cmap(0)
    },
    "3": {
        "w": 1,
        "g^2": 5,
        "m": 0.25,
        "lambda_val": 40,
        "times": np.arange(0, 10, 0.001),
        "marker": "o",
        "color":cmap(0)
    }
}

# Parameter Definition
thetas = np.linspace(-2, 4, 50)
fig, axs = plt.subplots(2, 1, figsize=(5, 5), sharex=True)
markers = ['o', 'v', '^'] 
colors = ["#1f77b4", "#ff7f0e", "#2ca02c"] 

for model_name, params in models_parameters.items():
    print(f"--- {model_name} ---")
    fal_ene = []
    fal_ene_a = []
    ground_states = []
    ground_states_a = []
    outlayers = []
    
    #Getting Parameters
    g_val = np.sqrt(params["g^2"])
    
    for alpha in thetas:
        alpha *= np.pi
        h_a = model_7a(
            m=params["m"],
            w=params["w"],
            g=g_val,
            lam=params["lambda_val"],
            theta=alpha,
            f_a = 2,
        )

        h = model_7(
            m=params["m"],
            w=params["w"],
            g=g_val,
            lam=params["lambda_val"],
            theta=alpha,
        )
        
        opt_a = FalqonOptimizer(h_cost=h_a)
        opt = FalqonOptimizer(h_cost=h)
    
        # Get the true ground state energy and vector for plotting
        en_a = opt_a.ground_state_energy
        en = opt.ground_state_energy

        ground_states_a.append(en_a)
        ground_states.append(en)
        
        '''
        # Falqon
        energies, final_state, betas = opt_a.run(
            time_steps= params["times"],
            ite=False)
        fal_ene_a.append(energies[-1])
        
        energies, final_state, betas = opt.run(
            time_steps= params["times"],
            ite=False)
        fal_ene.append(energies[-1])
        '''
    print("model", model_name)
    idx = int(model_name) - 1
    
    axs[0].plot(thetas, ground_states,color=colors[idx], marker=markers[idx], markersize=5,linewidth=1.5,label="g^2=" + str(params["g^2"]))
    axs[1].plot(thetas, ground_states_a,color=colors[idx], marker=markers[idx], markersize=5,linewidth=1.5,label="g^2=" + str(params["g^2"]))
    #axs[0].plot(thetas, fal_ene, color=colors[idx],label="g^2=" + str(params["g^2"]))
    #axs[1].plot(thetas, fal_ene_a,color=colors[idx], label="g^2=" + str(params["g^2"]))

axs[0].set_ylabel("Energy")
axs[0].legend()
axs[0].grid(True)
axs[0].set_ylim(79,86)
axs[1].set_xlim(-2.1,4.1)
axs[1].set_ylim(79,86)
axs[1].set_xticks([-2, -1, 0, 1, 2, 3, 4])
#axs[1].set_yticks([36, 38, 40, 42, 44, 46])
axs[1].set_xlabel("thetas")
axs[1].set_ylabel("Energy")
axs[1].grid(True)

axs[0].tick_params(labelsize=14)
axs[1].tick_params(labelsize=14)
plt.tight_layout()
plt.savefig("fig_new.png")
plt.savefig("fig_new.eps")
plt.show()