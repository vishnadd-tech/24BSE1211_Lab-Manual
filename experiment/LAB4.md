## Experiment 4: Evaluating Divergence and Curl of a Vector Field and Visualize (CO1)

### Aim
Compute the divergence and curl of a vector field and visualize.

### Theory & Computational Context
* **Analytical Formulation:** For a differentiable 3D vector field $\mathbf{F}(x, y, z) = P\mathbf{i} + Q\mathbf{j} + R\mathbf{k}$:

  1. **Divergence ($\nabla \cdot \mathbf{F}$):** A scalar field measuring the net volumetric outflow rate per unit volume at a point (if $\nabla \cdot \mathbf{F} = 0$, the field is *solenoidal / incompressible*):
     $$\nabla \cdot \mathbf{F} = \frac{\partial P}{\partial x} + \frac{\partial Q}{\partial y} + \frac{\partial R}{\partial z}$$
  2. **Curl ($\nabla \times \mathbf{F}$):** A vector field measuring the local rotational vorticity and axis of spin (if $\nabla \times \mathbf{F} = \mathbf{0}$, the field is *irrotational / conservative*):
     $$\nabla \times \mathbf{F} = \begin{vmatrix} \mathbf{i} & \mathbf{j} & \mathbf{k} \\ \frac{\partial}{\partial x} & \frac{\partial}{\partial y} & \frac{\partial}{\partial z} \\ P & Q & R \end{vmatrix} = \left(\frac{\partial R}{\partial y} - \frac{\partial Q}{\partial z}\right)\mathbf{i} + \left(\frac{\partial P}{\partial z} - \frac{\partial R}{\partial x}\right)\mathbf{j} + \left(\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y}\right)\mathbf{k}$$
* **Computational Bridge (CO1):** Symbolic operators `sp.vector.divergence()` and `sp.vector.curl()` compute exact expressions, which are vectorized over 3D meshgrids via `sp.lambdify` and verified against 3D central finite differences.

### Algorithm
* **Step 1:** Import the libraries `Numpy`, `Sympy`, and `Axes3D` (`matplotlib.pyplot`).
* **Step 2:** Define the 3D coordinate system (`sp.vector.CoordSys3D('N')`).
* **Step 3:** Define the vector field $\mathbf{F}$.
* **Step 4:** Compute the divergence $\nabla \cdot \mathbf{F}$.
* **Step 5:** Compute the curl $\nabla \times \mathbf{F}$.
* **Step 6:** Define a 3D grid of points $(X, Y, Z)$.
* **Step 7:** Initialize arrays $(U, V, W)$ to store the vector field components.
* **Step 8:** Initialize arrays $(\text{Curl\_U}, \text{Curl\_V}, \text{Curl\_W})$ to store the curl components.
* **Step 9:** Evaluate the vector field and curl at each grid point.
* **Step 10:** Plot the original vector field in a 3D subplot.
* **Step 11:** Plot the curl of the vector field in an adjacent 3D subplot.

### Case
Find the divergence and curl of the vector field $\mathbf{F} = xy\mathbf{i} + yz\mathbf{j} + zx\mathbf{k}$ and plot the vector fields over $[-1, 1]^3$.

```{pyodide-python}

import sympy as sp
from sympy.vector import CoordSys3D, divergence, curl
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Define coordinate system
N = CoordSys3D('N')

# Step 2: Define vector field
F_base = (
    (N.x * N.y) * N.i
    + (N.y * N.z) * N.j
    + (N.z * N.x) * N.k
)

# Step 3: Calculate divergence and curl
divergence_F = divergence(F_base)
curl_F = curl(F_base)

print("=== THEORY CHECKPOINT ===")
print("1. Symbolic Divergence:", divergence_F)
print("2. Symbolic Curl:", curl_F)

# Step 4: Define numerical functions
x, y, z = sp.symbols('x y z')

F_num = sp.lambdify(
    (x, y, z),
    (x*y, y*z, z*x),
    'numpy'
)

curl_num = sp.lambdify(
    (x, y, z),
    (-y, -z, -x),
    'numpy'
)

# Step 5: Create 3D grid
grid_pts = np.linspace(-1, 1, 6)

X, Y, Z = np.meshgrid(
    grid_pts, grid_pts, grid_pts
)

U, V, W = F_num(X, Y, Z)
Curl_U, Curl_V, Curl_W = curl_num(X, Y, Z)

# Step 6: Numerical finite-difference verification
h = 1e-5
p0 = (1.0, 2.0, 3.0)

div_fd = (
    (F_num(p0[0]+h, p0[1], p0[2])[0] -
     F_num(p0[0]-h, p0[1], p0[2])[0]) / (2*h)

    + (F_num(p0[0], p0[1]+h, p0[2])[1] -
       F_num(p0[0], p0[1]-h, p0[2])[1]) / (2*h)

    + (F_num(p0[0], p0[1], p0[2]+h)[2] -
       F_num(p0[0], p0[1], p0[2]-h)[2]) / (2*h)
)

print(
    f"3. Numerical FD Divergence at (1,2,3): "
    f"{div_fd:.6f}"
)

print("Exact Divergence:", sum(p0))

# Step 7: Plot vector field and curl
fig = plt.figure(figsize=(12, 5))

# Original vector field
ax1 = fig.add_subplot(121, projection='3d')

ax1.quiver(
    X, Y, Z, U, V, W,
    length=0.2,
    normalize=True,
    color='royalblue'
)

ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Z')
ax1.set_title('Original Vector Field')

# Curl vector field
ax2 = fig.add_subplot(122, projection='3d')

ax2.quiver(
    X, Y, Z,
    Curl_U, Curl_V, Curl_W,
    length=0.2,
    normalize=True,
    color='red'
)

ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_zlabel('Z')
ax2.set_title('Curl of Vector Field')

plt.tight_layout()
plt.show()

```

### Result and Discussion
Evaluated the divergence and curl of the given vector field $\mathbf{F} = xy\mathbf{i} + yz\mathbf{j} + zx\mathbf{k}$. Identified divergence as a scalar field ($x+y+z$) and curl as a vector field ($-y\mathbf{i} - z\mathbf{j} - x\mathbf{k}$). Plotted the vector field and curl using `NumPy` and `Axes3D`.

### Application Problems

#### Application Problem 1: Vorticity and Fluid Flow in a Pipe
**Problem Statement:**
Consider a cylindrical pipe through which fluid is flowing. The velocity field of the fluid inside the pipe is described by a three-dimensional vector field $\mathbf{V}(x,y,z) = (-y, x, 0)$.

* **(i)** Determine the divergence $\nabla \cdot \mathbf{V}$, which measures the net rate of fluid flow out of a point, at any point $(x, y, z)$ in the pipe.
* **(ii)** Determine the curl $\nabla \times \mathbf{V}$, which measures the rotation or swirling strength of the fluid around a point, at any point $(x, y, z)$ in the pipe.

#### Application Problem 2: Magnetic Field Around a Current-Carrying Wire
**Problem Statement:**
Consider a long, straight wire carrying a steady electric current $I$ along the $z$-axis. The magnetic field $\mathbf{B}$ around the wire is described by a three-dimensional vector field $\mathbf{B}(x,y,z)$. According to Ampère's Law, the magnetic field in Cartesian coordinates around a long, straight wire is given by:
$$\mathbf{B}_{\text{circular}}(x,y,z) = \left(-\frac{\mu_0 I y}{2\pi(x^2+y^2)}, +\frac{\mu_0 I x}{2\pi(x^2+y^2)}, 0\right)$$

*(Note: In the printed manual on Page 28, the second component is printed with a minus sign as $-\frac{\mu_0 I x}{2\pi(x^2+y^2)}$. Both the physical Biot-Savart circular field and the printed manual expression are evaluated below).* Here $\mu_0$ is the permeability of free space, $x$ and $y$ are the Cartesian coordinates perpendicular to the wire, and $z$ is the position along the wire. [Given $\mu_0 = 4\pi \times 10^{-7}, I = 1$].

* **(i)** Determine the divergence $\nabla \cdot \mathbf{B}$, which measures the net rate of magnetic field lines leaving a point, at any point $(x, y, z)$ in the space around the wire.
* **(ii)** Determine the curl $\nabla \times \mathbf{B}$, which measures the rotation or swirling strength of the magnetic field around a point, at any point $(x, y, z)$ in the space around the wire.

```{pyodide-python}
import sympy as sp
x, y, z = sp.symbols('x y z', real=True)

# Application Problem 1: Pipe Velocity Field V = (-y, x, 0)
V_pipe = sp.Matrix([-y, x, 0])
div_V = sp.diff(V_pipe[0], x) + sp.diff(V_pipe[1], y) + sp.diff(V_pipe[2], z)
curl_V = sp.Matrix([
    sp.diff(V_pipe[2], y) - sp.diff(V_pipe[1], z),
    sp.diff(V_pipe[0], z) - sp.diff(V_pipe[2], x),
    sp.diff(V_pipe[1], x) - sp.diff(V_pipe[0], y)
])

print("=== APPLICATION PROBLEM 1: FLUID FLOW IN A PIPE V = (-y, x, 0) ===")
print("(i)  Divergence (nabla . V):", div_V, "-> Incompressible / Solenoidal flow")
print("(ii) Curl (nabla x V)      :", list(curl_V), "-> Uniform axial vorticity (0, 0, 2)")

# Application Problem 2: Magnetic Field Around Current-Carrying Wire (mu0 = 4*pi*10^-7, I = 1)
k_mag = sp.Symbol('k_mag')  # k_mag = mu0 * I / (2*pi) = 2e-7
r2 = x**2 + y**2

# Physical Biot-Savart Circular Field: (-y, +x, 0) / (x^2 + y^2)
B_true = sp.Matrix([-k_mag * y / r2, k_mag * x / r2, 0])
div_B_true = sp.simplify(sp.diff(B_true[0], x) + sp.diff(B_true[1], y))
curl_Bz_true = sp.simplify(sp.diff(B_true[1], x) - sp.diff(B_true[0], y))

# Printed Manual Page 28 Formula: (-y, -x, 0) / (x^2 + y^2)
B_printed = sp.Matrix([-k_mag * y / r2, -k_mag * x / r2, 0])
div_B_printed = sp.simplify(sp.diff(B_printed[0], x) + sp.diff(B_printed[1], y))
curl_Bz_printed = sp.simplify(sp.diff(B_printed[1], x) - sp.diff(B_printed[0], y))

print("\n=== APPLICATION PROBLEM 2: MAGNETIC FIELD AROUND WIRE (for x^2 + y^2 > 0) ===")
print("[Physical Circular Field B = k*(-y, +x, 0)/r^2] -> (i) div(B) =", div_B_true, "| (ii) curl(B) = (0, 0,", curl_Bz_true, ")")
print("[Printed Page 28 Formula B = k*(-y, -x, 0)/r^2] -> (i) div(B) =", div_B_printed, "| (ii) curl(B) = (0, 0,", curl_Bz_printed, ")")
```

---
https://colab.research.google.com/drive/1pvXcoPGa3HFGEjKbEwSrC6eK2l2l4cdv#scrollTo=xGqG0YQbFhp3
