# Hard-Constrained Log-Space Physics-Informed Neural Networks for Tachyon Inflation

This repository contains the PyTorch implementation for solving, reproducing, and extending the slow-roll hierarchy and potential reconstruction of tachyon inflation using hard-constrained log-space Physics-Informed Neural Networks (PINNs).

## Overview

The codebase provides mesh-free neural differential equation solvers for:
- **Baseline slow-roll and Hubble models**: Reproduction of exponential, exponential-of-power, power-law, shifted power-law, hyperbolic, and $\lambda \cosh^{-1/2}\vartheta$ tachyon models, along with linear slow-roll flow ($\epsilon_2 = \alpha \epsilon_1 + \beta$) and dimensionless potentials.
- **Log-space Hubble equation solver**: Hard-constrained neural ansatz for $g(\vartheta) = \ln h(\vartheta)$ enforcing monotonicity and the tachyon reality condition $\epsilon_1(\vartheta) \le 3/2$.
- **Coupled background system**: Joint PINN evolution of $[\vartheta(\tau), \ln(a/a_0)(\tau)]$ with automatic-differentiation reconstruction of $V(\vartheta)$.
- **Quadratic slow-roll extension**: Generalization to $\epsilon_2 = \alpha \epsilon_1 + \beta + \gamma \epsilon_1^2$ solved in log-space $y = \ln \epsilon_1$ to compute $(n_s, r, \alpha_s)$.
- **Observational inverse problem**: Two-stage pipeline pairing fixed-step differentiable RK4 parameter discovery for target $(n_s, r)$ observables with a generalized log-space PINN to recover $h(\vartheta)$ and $V(\vartheta)/V(\vartheta_0)$.
- **Methodological ablation**: Comparison between the hard-constrained log-space PINN and a soft-constrained direct $\epsilon_1$-space baseline across accuracy, stability, and runtime.

## Requirements

- Python 3.9+
- PyTorch
- NumPy
- SciPy
- Matplotlib

Install dependencies via:

```bash
pip install torch numpy scipy matplotlib
