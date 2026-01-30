import numpy as np
from qiskit.quantum_info import SparsePauliOp
import matplotlib.pyplot as plt
import sys
import os
from scipy.linalg import eigh

# 1. Manually add the project root to the path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from VQA_diophantine.coop.kernel.falqon import FalqonOptimizer
from VQA_diophantine.falqon.hamiltonian import *
from VQA_diophantine.falqon.model_7 import models_parameters


# Parameter Definition
thetas = np.linspace(-2*np.pi, 2*np.pi,50)

# Define simulation times
T_max = 50
dt = 0.04  
times = np.arange(0, T_max, dt)

# 4. Run the simulation and save the results

for model_name, params in models_parameters.items():
    print(f"--- {model_name} ---")

    # --- Fix: Create unique save file name ---
    clean_name = model_name.replace(' ', '_').replace(':', '').replace('-', '_')
    save_file = f"falqon_time_{clean_name}.pkl"


    g_val = np.sqrt(params["g^2"])
    

    h_cost_hamiltonian = model_7(
        m=params["m"],
        w=params["w"],
        g=g_val,
        lambda_val=params["lambda_val"], # Use lambda_ since 'lambda' is reserved
        theta_val=params["theta_val"]
    )
    
    optimizer = FalqonOptimizer(h_cost=h_cost_hamiltonian)
    
    optimizer.metric(
        save_file,
        cost_ground_state_energy=optimizer.ground_state_energy,
    )