import pandas as pd
import numpy as np
from pulp import LpMaximize, LpProblem, LpVariable, lpSum, PULP_CBC_CMD


def load_data():
    # Load availability data
    TE = pd.read_csv("D:/courses/Optimization/optimization/Employer_availability.csv", header=0).to_numpy(
        dtype=np.float64)
    print("..>. Availability data loaded.")

    # Load meeting preferences
    CB = pd.read_csv("D:/courses/Optimization/optimization/Buyer_prefrences.csv", header=0).to_numpy(dtype=np.float64)
    print("...> Preferences data loaded.")

    # Generate random interest data
    CE = np.random.randint(0, 6, size=CB.shape)
    print("All data loaded successfully!")

    return TE, CB, CE


if __name__ == "__main__":
    TE, CB, CE = load_data()


def create_schedule(TE, CB, CE, N_MIN=1, N_MAX=3, alpha=0.8, verbose=1):
    numB, numP = CB.shape  # Buyers, Employees
    numT = TE.shape[1]  # Time slots

    # Initialize optimization model
    model = LpProblem(name="scheduling_optimization", sense=LpMaximize)

    # Decision variable: Meeting assignment per time slot
    y = LpVariable.dicts("y", (range(numB), range(numP), range(numT)), cat="Binary")

    # Ensure employee availability is respected
    for j in range(numP):
        for k in range(numT):
            model += lpSum(y[i][j][k] for i in range(numB)) <= TE[j][k]

    # Ensure a buyer meets at most one employee per time slot
    for i in range(numB):
        for k in range(numT):
            model += lpSum(y[i][j][k] for j in range(numP)) <= 1

    # Prevent multiple meetings between the same pair
    for i in range(numB):
        for j in range(numP):
            model += lpSum(y[i][j][k] for k in range(numT)) <= 1

    # Enforce meeting constraints per buyer
    for i in range(numB):
        model += lpSum(y[i][j][k] for j in range(numP) for k in range(numT)) >= N_MIN
        model += lpSum(y[i][j][k] for j in range(numP) for k in range(numT)) <= N_MAX

    # Restrict meetings to requested pairings
    for i in range(numB):
        for j in range(numP):
            for k in range(numT):
                model += y[i][j][k] <= (CB[i][j] > 0)

    # Define x_ij for overall meeting assignment
    x = LpVariable.dicts("x", (range(numB), range(numP)), cat="Binary")
    for i in range(numB):
        for j in range(numP):
            model += x[i][j] == lpSum(y[i][j][k] for k in range(numT))

    # Define satisfaction scores
    FB = LpVariable.dicts("FB", range(numB))
    FE = LpVariable.dicts("FE", range(numP))

    for i in range(numB):
        model += FB[i] == lpSum(x[i][j] * CB[i][j] for j in range(numP))

    for j in range(numP):
        model += FE[j] == lpSum(x[i][j] * CE[i][j] for i in range(numB))

    # Objective: Maximize overall satisfaction
    model += alpha * lpSum(FB[i] for i in range(numB)) + (1 - alpha) * lpSum(FE[j] for j in range(numP))

    # Solve optimization problem
    solver = PULP_CBC_CMD(msg=True)
    model.solve(solver)

    # Extract results
    totalMeetings = sum(y[i][j][k].varValue for i in range(numB) for j in range(numP) for k in range(numT))
    FFB = [FB[i].varValue for i in range(numB)]
    FFE = [FE[j].varValue for j in range(numP)]

    if verbose:
        print("Constraints Enforced:")
        print("---------------------------------------------------------------")
        print(f"- Each buyer has at least {N_MIN} meeting(s).")
        print(f"- Each buyer is limited to {N_MAX} meeting(s).")
        print("- Employees can meet multiple buyers if their schedule allows.")
        print(f"- Buyer satisfaction weighted at {alpha * 100}%, Employee satisfaction at {(1 - alpha) * 100}%.")
        print()
        print("Results:")
        print("---------------------------------------------------------------")
        print(f"Total requested meetings: {np.sum(CB > 0)}")
        print(f"Total scheduled meetings: {int(totalMeetings)}")
        print(f"Average buyer satisfaction: {np.mean(FFB)}")
        print(f"Average employee satisfaction: {np.mean(FFE)}")
        print(f"Avg. requested meetings per buyer: {np.sum(CB > 0) / numB}")
        print(f"Avg. scheduled meetings per buyer: {int(totalMeetings) / numB}")
        print("---------------------------------------------------------------")
        print(f"Solution status: {model.status}")

    return model, y, FFB, FFE


TE, CB, CE = load_data()

model, y, FB, FE = create_schedule(TE, CB, CE, N_MIN=2, N_MAX=3, alpha=1)
