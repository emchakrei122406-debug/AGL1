# --------------------------------------------------------------
# Project II: Linear Regression with Least Squares
# Implementation in Python (with explanations)
# --------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------------------
# 1. DATA COLLECTION
# You can replace this dataset with your own real data.
# Example: Study Hours (x) vs Exam Scores (y)
# --------------------------------------------------------------

x = np.array([2, 3, 5, 7, 9], dtype=float)   # predictor variable
y = np.array([65, 70, 75, 85, 95], dtype=float)  # response variable

n = len(x)   # number of data points


# --------------------------------------------------------------
# 2. FORMULATE THE REGRESSION PROBLEM IN MATRIX FORM
# Matrix A must contain:
#  - first column of 1's (for intercept β0)
#  - second column = x values (for slope β1)
#
# Vector y contains the output scores.
# --------------------------------------------------------------

A = np.column_stack((np.ones(n), x))   # Matrix A = [1  x]
y_vec = y.reshape(-1, 1)               # Convert y to column vector


# --------------------------------------------------------------
# 3. TASK A & B: SOLVE NORMAL EQUATION
# β = (Aᵀ A)^(-1) Aᵀ y
#
# We do NOT compute the inverse explicitly (less stable).
# Instead, solve the system:
#       (AᵀA) β = Aᵀ y
# --------------------------------------------------------------

AtA = A.T @ A        # Compute AᵀA
At_y = A.T @ y_vec   # Compute Aᵀy

# Solve for β (β0 and β1)
beta = np.linalg.solve(AtA, At_y)

beta0 = beta[0, 0]   # Intercept
beta1 = beta[1, 0]   # Slope

print("Regression Coefficients:")
print(f"β0 (intercept) = {beta0:.4f}")
print(f"β1 (slope)     = {beta1:.4f}\n")


# --------------------------------------------------------------
# 4. TASK C: GENERATE PREDICTIONS AND RESIDUALS
# --------------------------------------------------------------

y_pred = A @ beta   # compute predicted values ŷ

# Residuals: r_i = y_i - ŷ_i
residuals = y_vec - y_pred

# Mean Squared Error (MSE)
MSE = np.mean((residuals)**2)

print("Residuals (yi - ŷi):")
print(np.round(residuals.flatten(), 3))

print(f"\nMean Squared Error (MSE): {MSE:.4f}\n")


# --------------------------------------------------------------
# 5. TASK C: PLOT DATA AND REGRESSION LINE
# --------------------------------------------------------------

plt.figure(figsize=(8, 5))

# Scatter plot of the original data
plt.scatter(x, y, color='blue', label='Data Points')

# Plot the regression line
plt.plot(x, y_pred, color='red', label=f'Fitted Line: y = {beta0:.2f} + {beta1:.2f}x')

# Labeling the graph
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.title("Linear Regression Using Least Squares")
plt.legend()
plt.grid()
plt.show()


# --------------------------------------------------------------
# 6. OPTIONAL EXTENSION: TWO-PREDICTOR LINEAR REGRESSION (PLANE)
# Example: Study Hours & Sleep Hours → Exam Score
# --------------------------------------------------------------

# Uncomment to run the optional 3D regression plane example:

"""
from mpl_toolkits.mplot3d import Axes3D

# Dummy second predictor (sleep hours)
sleep = np.array([7, 6.5, 7.2, 6.8, 6.3])

# Matrix for plane: A2 = [1  x  sleep]
A2 = np.column_stack((np.ones(n), x, sleep))
y2 = y_vec  # using same exam scores

# Solve normal equation for 3 coefficients
beta2 = np.linalg.solve(A2.T @ A2, A2.T @ y2)

print("Plane Regression Coefficients:")
print(f"β0 = {beta2[0,0]:.4f}")
print(f"β1 (study hours) = {beta2[1,0]:.4f}")
print(f"β2 (sleep hours) = {beta2[2,0]:.4f}")

# 3D plot
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(x, sleep, y, color='blue', label="Data Points")

# Create plane surface
x_surf, sleep_surf = np.meshgrid(
    np.linspace(min(x), max(x), 10),
    np.linspace(min(sleep), max(sleep), 10)
)
y_surf = (beta2[0] + beta2[1] * x_surf + beta2[2] * sleep_surf)

ax.plot_surface(x_surf, sleep_surf, y_surf, alpha=0.3)

ax.set_xlabel("Study Hours")
ax.set_ylabel("Sleep Hours")
ax.set_zlabel("Exam Score")
ax.set_title("Regression Plane")
plt.show()
"""
