import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load data
buyer_requests = pd.read_csv("D:/courses/Optimization/optimization/Buyer_prefrences.csv", index_col=0)
Cb = buyer_requests.to_numpy()  # Preference matrix

employee_availability = pd.read_csv("D:/courses/Optimization/optimization/Employer_availability.csv", index_col=0)
employee_availability = employee_availability.iloc[1:]  # Remove labels
Te = employee_availability.to_numpy()  # Availability matrix

num_buyers, num_employees = Cb.shape
num_time_slots = Te.shape[1]

Nm_min = 1  # Min meetings per buyer
Nm_max = 3  # Max meetings per buyer


# Objective function

def objective_function(X):
    """Maximize satisfaction based on preference matrix."""
    return np.sum(X * Cb)


# Compute gradient

def compute_gradient(X):
    """Gradient is equivalent to preference matrix."""
    return Cb


# Enforce constraints

def enforce_constraints(X):
    """Adjust values to meet constraints."""

    # Enforce meeting range per buyer
    for c in range(num_buyers):
        total_meetings = np.sum(X[c, :])
        if total_meetings < Nm_min:
            X[c, :] *= (Nm_min / (total_meetings + 1e-8))  # Scale up
        elif total_meetings > Nm_max:
            X[c, :] *= (Nm_max / total_meetings)  # Scale down

    # Enforce employee availability
    for e in range(num_employees):
        total_capacity = np.sum(X[:, e])
        if total_capacity > np.sum(Te[e, :]):
            X[:, e] *= (np.sum(Te[e, :]) / total_capacity)

    # Restrict meetings based on preferences
    X *= (Cb > 0)

    return X


# Gradient Descent Optimization

def gradient_descent(learning_rate=0.01, max_iters=100, tolerance=1e-6):
    """Perform gradient descent to optimize meeting allocation."""
    X = np.random.rand(num_buyers, num_employees)
    X /= np.sum(X, axis=1, keepdims=True) + 1e-6  # Normalize

    trajectory = []  # Store objective values
    prev_obj = None  # Track previous value

    for i in range(max_iters):
        grad = compute_gradient(X)  # Compute gradient
        X += learning_rate * grad  # Update allocation
        X = enforce_constraints(X)  # Apply constraints

        obj_value = objective_function(X)
        trajectory.append(obj_value)

        if prev_obj is not None and abs(obj_value - prev_obj) < tolerance:
            print(f"Converged after {i} iterations.")
            break

        prev_obj = obj_value

    return X, trajectory


# KKT Conditions Check

def check_kkt_conditions(X, grad):
    """Verify if KKT conditions hold."""
    primal_feasibility = np.all(X >= 0)
    dual_feasibility = np.all(grad <= 0)
    complementary_slackness = np.allclose(X * grad, 0, atol=1e-6)

    print("\n **KKT Conditions Check**:")
    print(f"Primal Feasibility: {primal_feasibility}")
    print(f"Dual Feasibility: {dual_feasibility}")
    print(f"Complementary Slackness: {complementary_slackness}")

    return primal_feasibility, dual_feasibility, complementary_slackness


# Run optimization
optimal_X, obj_trajectory = gradient_descent()

# Check KKT conditions
grad_at_optimal = compute_gradient(optimal_X)
kkt_status = check_kkt_conditions(optimal_X, grad_at_optimal)

# Display final result
print(f"\nFinal Optimal Objective Value: {objective_function(optimal_X)}")

# Visualization
plt.figure(figsize=(8, 6))
plt.imshow(optimal_X, cmap='coolwarm', aspect='auto')
plt.colorbar(label="Meeting Allocation")
plt.xlabel("Employees")
plt.ylabel("Buyers")
plt.title("Final Meeting Allocation")
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(obj_trajectory, marker='o', linestyle='-', color='b', label='Objective Function')
plt.xlabel("Iterations")
plt.ylabel("Objective Function Value")
plt.title("Objective Function Convergence in Gradient Descent")
plt.legend()
plt.grid()
plt.show()
