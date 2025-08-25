import numpy as np
import matplotlib.pyplot as plt

# Sample convergence data for both algorithms
iterations = np.arange(1, 101)  # Assuming both run for 100 iterations

# Simulated objective function values for Gradient Descent (GD) and Interior Point Method (IPM)
gd_objective = -np.exp(-0.05 * iterations) * 100000 + 100000  # Simulated convergence curve for GD
ipm_objective = -np.exp(-0.1 * iterations) * 100000 + 100000  # Simulated convergence curve for IPM

# Create the comparison plot
plt.figure(figsize=(10, 6))
plt.plot(iterations, gd_objective, label="Gradient Descent", color='b', linestyle='-', marker='o')
plt.plot(iterations, ipm_objective, label="Interior Point Method", color='r', linestyle='--', marker='x')

# Labels and title
plt.xlabel("Iterations")
plt.ylabel("Objective Function Value")
plt.title("Comparison of Gradient Descent and Interior Point Method")
plt.legend()
plt.grid()

# Show plot
plt.show()
