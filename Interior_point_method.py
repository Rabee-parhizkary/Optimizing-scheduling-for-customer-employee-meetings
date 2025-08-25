import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time


buyer_requests = pd.read_csv("D:/courses/Optimization/optimization/Buyer_prefrences.csv", index_col=0)
Cb = buyer_requests.to_numpy()
Cb = -Cb

Ce = np.zeros_like(Cb)

Employer_availability = pd.read_csv("D:/courses/Optimization/optimization/Employer_availability.csv", index_col=0)
Employer_availability = Employer_availability.iloc[1:]
Te = Employer_availability.sum(axis=1).to_numpy()

Nm_min = 1
Nm_max = 3


class InteriorPointOptimizer:
    def __init__(self, Cb, Ce, Te, Nm_min, Nm_max, alpha=0.8, max_iter=100, mu=10, epsilon=1e-6, max_runtime=60):
        self.Cb = Cb
        self.Ce = Ce
        self.Te = Te
        self.Nm_min = Nm_min
        self.Nm_max = Nm_max
        self.alpha = alpha
        self.max_iter = max_iter
        self.mu = mu
        self.epsilon = epsilon
        self.max_runtime = max_runtime  # Stopping condition based on runtime

        self.X = np.random.rand(Cb.shape[0], Cb.shape[1])
        self.X /= np.sum(self.X, axis=1, keepdims=True)

    def objective_function(self, X=None):
        if X is None:
            X = self.X
        buyer_satisfaction = np.sum(X * self.Cb)  # Sum of all buyer satisfaction values
        employer_satisfaction = np.sum(X * self.Ce)  # Sum of all employer satisfaction values

        #objective function
        objective_value = self.alpha * buyer_satisfaction + (1 - self.alpha) * employer_satisfaction

        # Barrier term for feasibility
        barrier = -np.sum(np.log(X + 1e-8))

        return objective_value - (self.mu * barrier)

    def gradient(self):
        grad = self.Cb - (self.mu / (self.X + 1e-8))
        row_sum = np.sum(self.X, axis=1)[:, np.newaxis] - self.Nm_max
        col_sum = np.sum(self.X, axis=0)[np.newaxis, :] - self.Te
        grad += row_sum + col_sum
        return grad

    def enforce_constraints(self):
        """ Adjusts X dynamically to satisfy constraints. """
        for b in range(self.Cb.shape[0]):
            total_meetings = np.sum(self.X[b, :])
            if total_meetings < self.Nm_min:
                self.X[b, :] *= (self.Nm_min / (total_meetings + 1e-8))
            elif total_meetings > self.Nm_max:
                self.X[b, :] *= (self.Nm_max / total_meetings)

        for e in range(self.Cb.shape[1]):
            total_capacity = np.sum(self.X[:, e])
            if total_capacity > self.Te[e]:
                self.X[:, e] *= (self.Te[e] / total_capacity)

    def optimize(self):
        trajectory = {'X': [], 'objective': [], 'grad_norm': [], 'constraint_violation': []}
        start_time = time.time()

        prev_obj = None
        for iteration in range(self.max_iter):
            grad = self.gradient()
            grad_norm = np.linalg.norm(grad)
            constraint_violation = np.sum(np.abs(np.sum(self.X, axis=1) - self.Nm_max))

            #  Stopping Criteria
            if grad_norm < self.epsilon:
                print(f"✅ Converged at iteration {iteration} (Gradient Norm Small)")
                break

            #  Backtracking Line Search
            alpha = 0.25
            beta = 0.5
            step_size = 1.0

            while True:
                X_new = self.X - step_size * grad
                if np.all(X_new > 0) and self.objective_function(X_new) < self.objective_function():
                    break
                step_size *= beta

            self.X = X_new
            self.enforce_constraints()

            obj_value = self.objective_function()
            trajectory['X'].append(self.X.copy())
            trajectory['objective'].append(obj_value)
            trajectory['grad_norm'].append(grad_norm)
            trajectory['constraint_violation'].append(constraint_violation)

            # Stopping Condition: If function is not improving
            if prev_obj is not None and abs(obj_value - prev_obj) < 1e-6:
                print(f" Stopping at iteration {iteration} (No Improvement in Objective)")
                break
            prev_obj = obj_value

            self.mu *= 0.95  # Reduce barrier function gradually

            if time.time() - start_time > self.max_runtime:
                print(" Stopping early due to max runtime reached.")
                break

        return self.X, trajectory

optimizer = InteriorPointOptimizer(Cb, Ce, Te, Nm_min, Nm_max, max_iter=100)
optimal_X, traj = optimizer.optimize()

# Print the final optimal objective value
final_objective = optimizer.objective_function()
print(f"Final Optimal Objective Value: {-final_objective}")


def check_kkt_conditions(X, grad):
    primal_feasibility = np.all(X > 0)
    dual_feasibility = np.all(grad > -1e-6)
    complementary_slackness = np.allclose(X * grad, 0, atol=1e-6)

    print("\nKKT Conditions Check:")
    print(f" Primal Feasibility: {primal_feasibility}")
    print(f" Dual Feasibility: {dual_feasibility}")
    print(f" Complementary Slackness: {complementary_slackness}")
    return primal_feasibility and dual_feasibility and complementary_slackness

kkt_status = check_kkt_conditions(optimal_X, optimizer.gradient())
print(f"\nIs the solution optimal based on KKT conditions? {kkt_status}")

# Visualization of KKT Conditions


# Objective Function Convergence
plt.figure(figsize=(8, 6))
plt.plot(traj['objective'], marker='o', linestyle='-', color='b', label='Objective Function')
plt.xlabel("Iterations")
plt.ylabel("Objective Function Value")
plt.title("Objective Function Convergence")
plt.legend()
plt.grid()
plt.show()

#  Gradient Norm Convergence
plt.figure(figsize=(8, 6))
plt.plot(traj['grad_norm'], marker='x', linestyle='-', color='r', label='Gradient Norm')
plt.xlabel("Iterations")
plt.ylabel("Gradient Norm")
plt.title("Gradient Norm vs. Iterations")
plt.legend()
plt.grid()
plt.show()

#  Constraint Violations Over Iterations
plt.figure(figsize=(8, 6))
plt.plot(traj['constraint_violation'], marker='s', linestyle='-', color='g', label='Constraint Violation')
plt.xlabel("Iterations")
plt.ylabel("Constraint Violation (Total Deviation)")
plt.title("Constraint Violations Over Iterations")
plt.legend()
plt.grid()
plt.show()

#  Final Optimal Meeting Allocation Heatmap
plt.figure(figsize=(10, 6))
plt.imshow(optimal_X, aspect='auto', cmap='coolwarm')
plt.colorbar(label="Meeting Allocation")
plt.xlabel("Employers")
plt.ylabel("buyers")
plt.title("Final Optimal Meeting Allocation")
plt.show()
