# strongCP

## Data and Codes for  
**“Quantum Simulation of Strong CP Violation and the Peccei–Quinn Mechanism”**

This repository contains numerical data, simulation results, and plotting scripts associated with the paper:

**Quantum Simulation of Strong CP Violation and the Peccei–Quinn Mechanism**  
Le Bin Ho  
arXiv:2512.13049 (2025)

## Overview

The strong CP problem is a fundamental open question in high-energy physics, related to the absence of observable CP violation in quantum chromodynamics (QCD). In this work, we propose a quantum simulation framework to study strong CP violation and its dynamical suppression via the Peccei–Quinn mechanism. The approach maps simplified field-theoretic models onto qubit-based quantum systems and employs optimization and feedback-based techniques to prepare ground states and explore vacuum structures.

This repository provides the data and scripts used to generate the numerical results and figures presented in the paper, with the aim of ensuring transparency and reproducibility.

## Contents

- `N3/` – Numerical data and plotting scripts for N3 case 
- `N7/` – Numerical data and plotting scripts for N7 case

Each directory includes the raw data files and the corresponding Python scripts used to reproduce the figures.

## Requirements

To reproduce the numerical results and figures, the following software is required:

- Python ≥ 3.9  
- NumPy  
- Matplotlib  
- Pandas  

(Optional: Jupyter Notebook for interactive analysis)

## Usage

1. Clone this repository:
   ```bash
   git clone https://github.com/echkon/strongCP.git
