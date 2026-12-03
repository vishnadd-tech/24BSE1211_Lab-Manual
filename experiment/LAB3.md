## Experiment 3: Evaluating Gradient of a Scalar Field and Visualize (CO1)

### Aim
Compute the gradient of a scalar field and visualize.

### Theory & Computational Context

* **Analytical Formulation:** Given a differentiable scalar field $f(x, y, z)$, the **gradient** $\nabla f$ is a vector field pointing in the direction of the maximum rate of increase of $f$, and is orthogonal to the level surfaces $f(x, y, z) = c$:
  $$\nabla f = \frac{\partial f}{\partial x}\mathbf{i} + \frac{\partial f}{\partial y}\mathbf{j} + \frac{\partial f}{\partial z}\mathbf{k}$$
  In heat transfer, heat flux follows $\mathbf{q} = -k\nabla T$, and in electrostatics, the electric field is the negative potential gradient $\mathbf{E} = -\nabla V$.
* **Computational Bridge (CO1):** Symbolically, `SymPy` computes exact partial derivatives `[sp.diff(f, var) for var in (x, y, z)]`. Numerically, on a discrete meshgrid with step spacing $h$, partial derivatives are approximated via the second-order **Central Finite-Difference Stencil** (`np.gradient`):
  $$\frac{\partial f}{\partial x}\bigg|_{(x_i, y_j)} \approx \frac{f(x_i + h, y_j) - f(x_i - h, y_j)}{2h} + O(h^2)$$

### Algorithm
* **Step 1:** Import the libraries `Numpy`, `Sympy`, and `Matplotlib`.
* **Step 2:** Define the symbolic coordinate variables `x, y, z`.
* **Step 3:** Define the scalar field $f(x, y, z)$.
* **Step 4:** Compute the symbolic gradient vector $\nabla f = \left[\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z}\right]$.
* **Step 5:** Define a 2D meshgrid of points $(X, Y)$ where you want to evaluate the gradient.
* **Step 6:** Initialize arrays $(U, V)$ to store the gradient components.
* **Step 7:** Evaluate the gradient components across the grid (and verify against the numerical central finite-difference gradient).
* **Step 8:** Plot the gradient vectors using `matplotlib` (`ax.quiver`).

### Case
Find the gradient of the scalar field $f = x^2 + y^2 + z^2$ and plot the gradient field in the $z = 0$ plane over $[-10, 10] \times [-10, 10]$.

```{pyodide-python}
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

# Step 2 & 3: Define the symbols and the scalar field
x, y, z = sp.symbols('x y z')
scalar_field = x**2 + y**2 + z**2

# Step 4: Compute the gradient symbolically
gradient = sp.Matrix([sp.diff(scalar_field, var) for var in (x, y, z)])
print("=== THEORY CHECKPOINT: BASE CASE ===")
print("Scalar Field f(x,y,z):", scalar_field)
print("Symbolic Gradient grad(f):", list(gradient))

# Step 5, 6 & 7: Define a grid of points and evaluate gradient components (z = 0 plane)
x_vals = np.linspace(-10, 10, 20)
y_vals = np.linspace(-10, 10, 20)
z_val = 0.0
X, Y = np.meshgrid(x_vals, y_vals)

grad_func = sp.lambdify((x, y, z), list(gradient), 'numpy')
U, V, W = grad_func(X, Y, z_val)

# CO1 Numerical Verifier: 2D Central Finite-Difference Gradient
dy = y_vals[1] - y_vals[0]
dx = x_vals[1] - x_vals[0]
df_dy_num, df_dx_num = np.gradient(X**2 + Y**2, dy, dx)
interior_err = np.max(np.abs(U[1:-1, 1:-1] - df_dx_num[1:-1, 1:-1]))
print(f"Numerical Finite-Difference Interior Max Error: {interior_err:.6e}")

# Step 8: Plot the gradient vectors using matplotlib
fig, ax = plt.subplots(figsize=(6, 4.8))
cp = ax.contourf(X, Y, X**2 + Y**2, levels=15, cmap='YlGnBu', alpha=0.55)
plt.colorbar(cp, ax=ax, label='f(x, y, 0)')
ax.quiver(X, Y, U, V, color='darkred')
ax.set_xlabel('X'); ax.set_ylabel('Y')
ax.set_title('Gradient Vectors of the Scalar Field f = x^2 + y^2 + z^2')
ax.axis('equal')
plt.tight_layout()
plt.show()
```

### Result and Discussion
Evaluated the gradient of the scalar field $f = x^2 + y^2 + z^2$ using `SymPy` as $(2x, 2y, 2z)$. Identified it as a vector field, verified it numerically via central finite differences, and plotted the vector field using `NumPy` and `Matplotlib` libraries.

### Application Problems

#### Application Problem 1: Temperature Distribution in a Metal Plate
**Problem Statement:**
Consider a thin metal plate with uniform thickness. The temperature distribution across the plate is described by a scalar field $T(x,y)$, where $T$ is the temperature at the point $(x, y)$ on the plate. The temperature distribution is given by the function:
$$T(x,y) = 100e^{-\frac{x^2+y^2}{2}}$$
where the temperature is measured in degrees Celsius and the coordinates $x$ and $y$ are measured in meters.

* **(i)** Determine the temperature gradient $\nabla T(x,y)$, which describes the rate and direction of the most rapid temperature increase at any point $(x, y)$ on the plate.
* **(ii)** Compute and visualize the temperature distribution $T(x,y)$ over a specified region of the plate.
* **(iii)** Compute and visualize the temperature gradient $\nabla T(x,y)$ over the same region of the plate.

#### Application Problem 2: Electric Potential Distribution in a Region
**Problem Statement:**
Consider a two-dimensional region with a static electric field. The electric potential $V(x,y)$ in this region is given by a scalar field that describes the potential at any point $(x,y)$. The electric potential distribution is given by the function:
$$V(x,y) = V_0 e^{-\frac{x^2+y^2}{2a^2}}$$
where $V_0$ is the maximum potential at the origin $(0,0)$, and $a$ is a characteristic length scale.

* **(i)** Determine the electric field $\mathbf{E}$, which is the negative gradient of the electric potential $-\nabla V$, at any point $(x,y)$ in the region.
* **(ii)** Compute and visualize the electric potential distribution $V(x,y)$ over a specified region.
* **(iii)** Compute and visualize the electric field $\mathbf{E}(x,y)$ over the same region.

```{pyodide-python}
x, y, V0, a = sp.symbols('x y V0 a', positive=True)

# (i) Symbolic Derivations for Application Problems 1 & 2
T_sym = 100 * sp.exp(-(x**2 + y**2) / 2)
grad_T_sym = [sp.diff(T_sym, x), sp.diff(T_sym, y)]

V_sym = V0 * sp.exp(-(x**2 + y**2) / (2 * a**2))
E_sym = [-sp.diff(V_sym, x), -sp.diff(V_sym, y)]  # E = -grad(V)

print("=== APPLICATION PROBLEMS THEORY CHECKPOINTS ===")
print("Problem 1 (i) Temperature Gradient grad(T):", grad_T_sym)
print("Problem 2 (i) Electric Field E = -grad(V) :", E_sym)

# Parameterized Numerical Evaluation (Seeded by Roll Number)
V0_val = 100.0 + (ROLL_SEED % 25)
a_val = 1.5 + (ROLL_SEED % 4) * 0.25

V_concrete = V_sym.subs({V0: V0_val, a: a_val})
E_concrete = [expr.subs({V0: V0_val, a: a_val}) for expr in E_sym]

T_func = sp.lambdify((x, y), T_sym, 'numpy')
gradT_func = sp.lambdify((x, y), grad_T_sym, 'numpy')
V_func = sp.lambdify((x, y), V_concrete, 'numpy')
E_func = sp.lambdify((x, y), E_concrete, 'numpy')

# Central Difference Numerical Verifier at test point (x0, y0) = (1.0, -0.5)
h_step = 1e-4
x0, y0 = 1.0, -0.5
dT_dx_fd = (T_func(x0 + h_step, y0) - T_func(x0 - h_step, y0)) / (2 * h_step)
dT_dx_ex, dT_dy_ex = gradT_func(x0, y0)
print(f"Finite-Difference Check at (1.0, -0.5): Exact dT/dx = {dT_dx_ex:.6f} | FD = {dT_dx_fd:.6f}")

# (ii) & (iii) Side-by-Side Visualization of Scalar Distributions & Vector Fields
grid_xy = np.linspace(-3, 3, 18)
Xg, Yg = np.meshgrid(grid_xy, grid_xy)
Tx, Ty = gradT_func(Xg, Yg)
Ex, Ey = E_func(Xg, Yg)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

c1 = ax1.contourf(Xg, Yg, T_func(Xg, Yg), levels=18, cmap='inferno', alpha=0.85)
plt.colorbar(c1, ax=ax1, label='T(x,y) [°C]')
ax1.quiver(Xg, Yg, Tx, Ty, color='white')
ax1.set_title(r'Problem 1: Thermal Plate $T(x,y)$ & $\nabla T$')
ax1.set_xlabel('x (m)'); ax1.set_ylabel('y (m)'); ax1.axis('equal')

c2 = ax2.contourf(Xg, Yg, V_func(Xg, Yg), levels=18, cmap='viridis', alpha=0.85)
plt.colorbar(c2, ax=ax2, label='V(x,y) [Volts]')
ax2.quiver(Xg, Yg, Ex, Ey, color='white')
ax2.set_title(f'Problem 2: Potential V(x,y) & Electric Field E = -grad V (a={a_val})')
ax2.set_xlabel('x (m)'); ax2.set_ylabel('y (m)'); ax2.axis('equal')

plt.tight_layout()
plt.show()
```

---
https://colab.research.google.com/drive/1Ujk3eAgYkq4ClWCPbKy0wOjNuG2V83Nl?usp=sharing
