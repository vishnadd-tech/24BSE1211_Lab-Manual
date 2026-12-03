## Experiment 7: Evaluate Surface Integrals Using Stokes' Theorem (CO3)

### Aim
Evaluate the surface integral of the curl of the vector field over a surface $S$ using Stokes' theorem.

### Theory & Computational Context

* **Analytical Formulation:** **Stokes' Theorem** relates the surface integral of the curl of a vector field $\mathbf{F}$ over an oriented surface $S$ to the line integral of $\mathbf{F}$ around the boundary curve $C = \partial S$:
  $$\oint_C \mathbf{F} \cdot d\mathbf{r} = \iint_S (\nabla \times \mathbf{F}) \cdot \mathbf{n}\,dS = \iint_D (\nabla \times \mathbf{F}) \cdot (\mathbf{r}_u \times \mathbf{r}_v)\,du\,dv$$
  where $\mathbf{r}(u, v)$ parametrizes $S$ and $\mathbf{N} = \mathbf{r}_u \times \mathbf{r}_v$ is the oriented surface normal vector.
* **Computational Bridge (CO3):** We compute the symbolic normal vector $\mathbf{r}_u \times \mathbf{r}_v$, evaluate the double integral over the $uv$-domain, verify equality with the 3-edge boundary line integral $\oint_C \mathbf{F}\cdot d\mathbf{r}$, and cross-check via 2D Midpoint Riemann summation over the triangular domain $u + v \le 1$.

### Algorithm
* **Step 1:** Import the libraries `Sympy`, `Numpy`, and `Matplotlib`.
* **Step 2:** Define the 3D vector field $\mathbf{F}(x, y, z)$.
* **Step 3:** Define the surface $S$ ($z = 1 - x - y$ in the first octant) using parameters $(u, v)$ and its boundary curve $C$.
* **Step 4:** Compute the curl of the vector field $\nabla \times \mathbf{F}$ and the upward surface normal vector $\mathbf{r}_u \times \mathbf{r}_v$.
* **Step 5:** Evaluate the surface integral $\iint_S (\nabla \times \mathbf{F}) \cdot (\mathbf{r}_u \times \mathbf{r}_v)\,dv\,du$ over $S$.
* **Step 6:** Define the numerical grid for the triangular surface in the first octant ($u + v \le 1$).
* **Step 7:** Create the 3D plot.
* **Step 8:** Plot the vector field arrows and the surface $S$.

### Case
Evaluate the surface integral of the curl of the vector field $\mathbf{F}(x,y,z) = (y, z, x)$ over the surface $S$, which is the part of the plane $z = 1 - x - y$ in the first octant, using Stokes' theorem.

```{pyodide-python}
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

# Step 2, 3 & 4: Define variables, vector field, surface parametrization, and curl
x, y, z, u, v, t = sp.symbols('x y z u v t', real=True)
F = sp.Matrix([y, z, x])

curl_F = sp.Matrix([
    sp.diff(F[2], y) - sp.diff(F[1], z),
    sp.diff(F[0], z) - sp.diff(F[2], x),
    sp.diff(F[1], x) - sp.diff(F[0], y)
])

r_uv = sp.Matrix([u, v, 1 - u - v])
r_u_diff = r_uv.diff(u)
r_v_diff = r_uv.diff(v)
normal_vector = r_u_diff.cross(r_v_diff)

# Step 5: Compute dot product and surface integral over uv-triangle (0 <= v <= 1-u, 0 <= u <= 1)
integrand = curl_F.dot(normal_vector)
integral_uv = sp.integrate(integrand, (v, 0, 1 - u), (u, 0, 1))

# Boundary Line Integral Verification along the 3 edges of the first-octant triangle
c1, c2, c3 = sp.Matrix([1 - t, t, 0]), sp.Matrix([0, 1 - t, t]), sp.Matrix([t, 0, 1 - t])
lhs_stokes = sum(sp.integrate(F.subs({x: c[0], y: c[1], z: c[2]}).dot(c.diff(t)), (t, 0, 1)) for c in (c1, c2, c3))

# CO3 Numerical 2D Triangle Midpoint Grid Verifier
N_g = 200
u_ed = np.linspace(0, 1, N_g + 1)
du = 1.0 / N_g
u_m, v_m = np.meshgrid(0.5*(u_ed[:-1] + u_ed[1:]), 0.5*(u_ed[:-1] + u_ed[1:]))
num_surf = np.sum(float(integrand) * (u_m + v_m <= 1.0) * (du**2))

print("=== THEORY CHECKPOINT: STOKES' THEOREM BASE CASE ===")
print("1. Curl of F (nabla x F)            :", list(curl_F))
print("2. Upward Normal Vector (r_u x r_v) :", list(normal_vector))
print("3. Integrand (nabla x F).(r_u x r_v):", integrand)
print(f"4. Exact Surface Integral           : {integral_uv} ({float(integral_uv):.6f})")
print(f"5. Boundary Line Integral (LHS)     : {lhs_stokes} | Numerical Grid Sum = {num_surf:.6f}")

# Step 6, 7 & 8: Create 3D plot of surface S and vector field F
u_vals = np.linspace(0, 1, 20)
v_vals = np.linspace(0, 1, 20)
U, V = np.meshgrid(u_vals, v_vals)
X, Y, Z = U.copy(), V.copy(), 1.0 - U - V
mask = (U + V > 1.0)
X[mask], Y[mask], Z[mask] = np.nan, np.nan, np.nan

fig = plt.figure(figsize=(7, 5))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X, Y, Z, color='lightblue', alpha=0.6, edgecolor='w', linewidth=0.5)

uq, vq = np.meshgrid(np.linspace(0.05, 0.8, 5), np.linspace(0.05, 0.8, 5))
m_q = (uq + vq <= 0.95)
xq, yq = uq[m_q], vq[m_q]
zq = 1.0 - xq - yq
ax.quiver(xq, yq, zq, yq, zq, xq, length=0.15, normalize=True, color='r')
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
ax.set_title('Surface z = 1 - x - y and Vector Field F(x, y, z) = (y, z, x)')
plt.tight_layout()
plt.show()
```

### Result and Discussion
Evaluated the surface integral of the curl of the vector field over the planar surface $S$ in the first octant using Stokes' theorem as $-\frac{3}{2}$, verified equality with the boundary line integral, and plotted the vector field and surface $S$ using `NumPy`.

### Application Problems

#### Application Problem 1: Computing the Circulation of a Velocity Field using Stokes' Theorem
**Problem Statement:**
Consider a spherical tank partially filled with water. The upper hemisphere of the sphere $x^2 + y^2 + z^2 = R^2$ (from the equator upwards) is the surface $S$ we are interested in. The fluid in the tank flows according to the velocity field $\mathbf{V}(x,y,z) = (y, -x, z)$. Compute the circulation of this fluid around the boundary of the hemisphere, which is the equator of the sphere.

#### Application Problem 2: Computing the Circulation of a Magnetic Field using Stokes' Theorem
**Problem Statement:**
Consider a spherical magnetic object, such as a magnetized metal sphere, where the upper hemisphere $x^2 + y^2 + z^2 = R^2$ (the portion above the equator) generates a magnetic field $\mathbf{B}(x,y,z) = (y, -x, z)$. Compute the circulation of this magnetic field around the boundary of this upper hemisphere, which corresponds to the equator of the sphere.

```{pyodide-python}
ROLL_SEED=19
R_sym, phi, theta, t = sp.symbols('R phi theta t', positive=True)

# Field V = B = (y, -x, z)
F_hemi = sp.Matrix([y, -x, z])
curl_hemi = sp.Matrix([
    sp.diff(F_hemi[2], y) - sp.diff(F_hemi[1], z),
    sp.diff(F_hemi[0], z) - sp.diff(F_hemi[2], x),
    sp.diff(F_hemi[1], x) - sp.diff(F_hemi[0], y)
])

# Method A (LHS): Boundary Line Integral along Equator r(t) = (R*cos(t), R*sin(t), 0), 0 <= t <= 2*pi
r_eq = sp.Matrix([R_sym * sp.cos(t), R_sym * sp.sin(t), 0])
F_eq = F_hemi.subs({x: r_eq[0], y: r_eq[1], z: r_eq[2]})
circ_line = sp.integrate(F_eq.dot(r_eq.diff(t)), (t, 0, 2 * sp.pi))

# Method B (RHS): Spherical Surface Integral over Upper Hemisphere (0 <= phi <= pi/2, 0 <= theta <= 2*pi)
n_dS = sp.Matrix([
    R_sym**2 * sp.sin(phi)**2 * sp.cos(theta),
    R_sym**2 * sp.sin(phi)**2 * sp.sin(theta),
    R_sym**2 * sp.sin(phi) * sp.cos(phi)
])
circ_surf = sp.integrate(curl_hemi.dot(n_dS), (phi, 0, sp.pi / 2), (theta, 0, 2 * sp.pi))

R_num = 1.0 + (ROLL_SEED % 5) * 0.5
print("=== APPLICATION PROBLEMS 1 & 2: UPPER HEMISPHERE STOKES' THEOREM V = B = (y, -x, z) ===")
print("1. Curl of Field (nabla x V)         :", list(curl_hemi))
print("2. Equatorial Line Integral (LHS)    :", circ_line)
print("3. Hemisphere Surface Integral (RHS) :", circ_surf)
print(f"4. Numerical Evaluation for R = {R_num}m : {float(circ_surf.subs(R_sym, R_num)):.6f}")
```

---

