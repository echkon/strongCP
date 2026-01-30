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
# --- Fix: Be specific about the import. We assume 'model' is the builder function ---
from VQA_diophantine.falqon.hamiltonian import model_7
from VQA_diophantine.falqon.model_7 import models_parameters


# This prevents it from conflicting with the imported 'model' function
for model_name, params in models_parameters.items():

    # --- Fix: Create unique save file name ---
    clean_name = model_name.replace(' ', '_').replace(':', '').replace('-', '_')
    save_file = f"falqon_time_{clean_name}.pkl"


    print(f"--- {model_name} ---")
    g_val = np.sqrt(params["g^2"])
    

    h_cost_hamiltonian = model_7(
        m=params["m"],
        w=params["w"],
        g=np.sqrt(params["g^2"]),
        lambda_val=params["lambda_val"], # Use lambda_ since 'lambda' is reserved
        theta_val=params["theta_val"]
    )
    
    optimizer = FalqonOptimizer(h_cost=h_cost_hamiltonian)
    
    # Get the true ground state energy and vector for plotting
    gs_energy = optimizer.ground_state_energy 
    gs_vector = optimizer.ground_state
    
    energies, final_state, betas = optimizer.run(
        time_steps=params["times"],
        store_states=True,  # Set to True to save states for infidelity plot
        save_filename=save_file
    )
    
    print(f"Final measured energy: {energies[-1]}")
    print(f"Final error: {np.abs(energies[-1] - gs_energy)}")
    print(f"Saved results to: {save_file}")
    print("-" * 20) # Add a separator for clarity