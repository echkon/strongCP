import numpy as np
from qiskit.quantum_info import SparsePauliOp
import matplotlib.pyplot as plt
import sys
import os
from scipy.linalg import eigh

sys.path.insert(0, '../../')

from source.falqon import FalqonOptimizer
from source.hamiltonian import *

cmap = plt.get_cmap("tab10")
models_parameters = {
    "1": {
        "w": 1,
        "g^2": 0.5,
        "m": 0.25,
        "lambda_val": 40,
        "times": np.arange(0, 10, 0.001),
        "marker": "o",
        "color":cmap(0)
    },
    "2": {
        "w": 1,
        "g^2": 1,
        "m": 0.25,
        "lambda_val": 40,
        "times": np.arange(0, 10, 0.001),
        "marker": "o",
        "color":cmap(0)
    },
    "3": {
        "w": 1,
        "g^2": 2,
        "m": 0.25,
        "lambda_val": 40,
        "times": np.arange(0, 10, 0.001),
        "marker": "o",
        "color":cmap(0)
    }
}

for model_name, params in models_parameters.items():
    print(f"--- {model_name} ---")
    
    h_cost_hamiltonian = model_7(
        m=params["m"],
        w=params["w"],
        g=np.sqrt(params["g^2"]),
        lambda_val=params["lambda_val"],
        theta_val= 0.0
    )
    
    optimizer = FalqonOptimizer(h_cost=h_cost_hamiltonian)
    gs_energy = optimizer.ground_state_energy 
    gs_vector = optimizer.ground_state
    
    energies, final_state, betas = optimizer.run(
        ite=False,
        time_steps=params["times"])
    
    print(f"Final measured energy: {energies[-1]}")
    print(f"Final error: {np.abs(energies[-1] - gs_energy)}")
    
    plt.plot(params["times"],energies)
    plt.plot(params["times"],[gs_energy]*len(params["times"]))
    plt.show()
    