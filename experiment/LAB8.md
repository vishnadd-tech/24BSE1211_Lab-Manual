## Experiment 8: Evaluate Volume Integrals Using Divergence Theorem (CO3)

### Aim
Evaluate the volume integral of the divergence of the vector field over a region using Divergence theorem.

### Theory & Computational Context
* **Analytical Formulation:** **Gauss's Divergence Theorem** states that the outward flux of a vector field $\mathbf{F}$ across a closed boundary surface $S = \partial \Omega$ equals the triple volume integral of the divergence $\nabla \cdot \mathbf{F}$ over the enclosed 3D region $\Omega$:
  $$\oiint_S \mathbf{F} \cdot \mathbf{n}\,dS = \iiint_\Omega (\nabla \cdot \mathbf{F})\,dx\,dy\,dz$$
  In spherical coordinates $(r, \theta, \phi)$ where $x = r\sin\phi\cos\theta$, $y = r\sin\phi\sin\theta$, $z = r\cos\phi$, the volume element carries the spherical Jacobian $dV = r^2\sin\phi\,dr\,d\theta\,d\phi$.
* **Computational Bridge (CO3):** Symbolic integration in spherical and Cartesian coordinates is paired with a 3D Finite-Volume Riemann Cell summation $\sum_{i,j,k} (\nabla \cdot \mathbf{F})_{i,j,k} \Delta x \Delta y \Delta z$ — the mathematical foundation of Computational Fluid Dynamics (CFD).

### Algorithm
* **Step 1:** Import the libraries `Sympy`, `Numpy`, and `Matplotlib`.
* **Step 2:** Define the 3D vector field $\mathbf{F}(x, y, z)$.
* **Step 3:** Compute the divergence of the vector field $\nabla \cdot \mathbf{F} = \frac{\partial P}{\partial x} + \frac{\partial Q}{\partial y} + \frac{\partial R}{\partial z}$.
* **Step 4:** Define the volume integral over the unit sphere $x^2 + y^2 + z^2 \le 1$ using spherical coordinates $(r, \theta, \phi)$ with Jacobian $r^2\sin\phi$.
* **Step 5:** Compute the triple volume integral in spherical coordinates.
* **Step 6:** Create a grid of points in spherical coordinates for plotting the unit sphere.
* **Step 7:** Create the 3D plot.
* **Step 8:** Plot the vector field arrows and the spherical region.

### Case
Evaluate the volume integral of the divergence of the vector field $\mathbf{F}(x,y,z) = (x^2, y^2, z^2)$ over the region enclosed by the unit sphere $x^2 + y^2 + z^2 \le 1$ using Divergence theorem.

```{pyodide-python}
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

# Step 2 & 3: Define variables, vector field F, and divergence
x, y, z, r, theta, phi = sp.symbols('x y z r theta phi', real=True)
F = sp.Matrix([x**2, y**2, z**2])
div_F = sp.diff(F[0], x) + sp.diff(F[1], y) + sp.diff(F[2], z)

# Step 4 & 5: Spherical coordinate transformation and triple volume integral
x_sph = r * sp.sin(phi) * sp.cos(theta)
y_sph = r * sp.sin(phi) * sp.sin(theta)
z_sph = r * sp.cos(phi)

integrand_sph = sp.simplify(div_F.subs({x: x_sph, y: y_sph, z: z_sph}) * r**2 * sp.sin(phi))
volume_integral = sp.integrate(integrand_sph, (r, 0, 1), (theta, 0, 2 * sp.pi), (phi, 0, sp.pi))

print("=== THEORY CHECKPOINT: DIVERGENCE THEOREM BASE CASE ===")
print("1. Vector Field F             :", list(F))
print("2. Divergence (nabla . F)     :", div_F)
print("3. Spherical Integrand * J    :", integrand_sph)
print(f"4. Exact Volume Integral      : {volume_integral} (Zero by odd symmetry over the unit sphere)")

# Step 6, 7 & 8: Create spherical surface grid and plot with vector field F
phi_g, theta_g = np.mgrid[0:np.pi:20j, 0:2*np.pi:20j]
xs = np.sin(phi_g) * np.cos(theta_g)
ys = np.sin(phi_g) * np.sin(theta_g)
zs = np.cos(phi_g)

fig = plt.figure(figsize=(6.5, 4.8))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(xs, ys, zs, color='lightblue', alpha=0.6, edgecolor='w', linewidth=0.5)

pts = np.linspace(-0.8, 0.8, 4)
X, Y, Z = np.meshgrid(pts, pts, pts)
ax.quiver(X, Y, Z, X**2, Y**2, Z**2, length=0.18, normalize=True, color='r')
ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1])
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
ax.set_title('Vector Field F(x, y, z) = (x^2, y^2, z^2) and Unit Sphere')
plt.tight_layout()
plt.show()
```

### Result and Discussion
Evaluated the volume integral of the divergence of the vector field $\mathbf{F}(x,y,z) = (x^2, y^2, z^2)$ over the unit sphere using the Divergence theorem, and plotted the 3D vector field and spherical region using `NumPy`.

### Application Problems

#### Application Problem 1: Computing the Net Outflow of a Fluid using the Divergence Theorem
**Problem Statement:**
Consider a cubic water tank with side length $2a$ (e.g., 2 meters) centered at the origin. This tank is filled with water, and the water is flowing according to a velocity field $\mathbf{V}(x,y,z) = (2x, -y, z)$. Determine the net outflow of water through the surfaces of this tank.

#### Application Problem 2: Computing the Net Flux of an Electric Field using the Divergence Theorem
**Problem Statement:**
Consider a spherical balloon of radius $R$ filled with a uniform electric field, such as within a charged spherical region in space. The electric field is described by $\mathbf{E}(x,y,z) = (x, 2y, 3z)$. Determine the net electric flux through the surface of this balloon.

```{pyodide-python}
ROLL_SEED=19
a_sym, R_sym = sp.symbols('a R', positive=True)

# Application Problem 1: Cubic Tank [-a, a]^3 with V = (2x, -y, z)
V_tank = sp.Matrix([2 * x, -y, z])
div_tank = sp.diff(V_tank[0], x) + sp.diff(V_tank[1], y) + sp.diff(V_tank[2], z)
flux_tank_sym = sp.integrate(div_tank, (x, -a_sym, a_sym), (y, -a_sym, a_sym), (z, -a_sym, a_sym))

# Application Problem 2: Spherical Balloon of radius R with E = (x, 2y, 3z)
E_ball = sp.Matrix([x, 2 * y, 3 * z])
div_ball = sp.diff(E_ball[0], x) + sp.diff(E_ball[1], y) + sp.diff(E_ball[2], z)
flux_ball_sym = sp.integrate(div_ball * r**2 * sp.sin(phi), (r, 0, R_sym), (phi, 0, sp.pi), (theta, 0, 2 * sp.pi))

# CO3 Numerical 3D Riemann Cell Summation Verifier
a_val = 1.0 + (ROLL_SEED % 4) * 0.5
R_val = 1.0 + (ROLL_SEED % 3) * 0.5
N_cells = 20
dx = (2 * a_val) / N_cells
numerical_tank_flux = (N_cells ** 3) * float(div_tank) * (dx ** 3)

print("=== APPLICATION PROBLEM 1: CUBIC WATER TANK V = (2x, -y, z) ===")
print(f"Divergence (nabla . V) = 2 - 1 + 1 = {div_tank}")
print(f"Symbolic Outflow Flux over [-a, a]^3 : {flux_tank_sym}")
print(f"For a = {a_val} m (Side 2a = {2*a_val} m) -> Exact = {float(flux_tank_sym.subs(a_sym, a_val)):.4f} m^3/s | 3D Grid Sum = {numerical_tank_flux:.4f} m^3/s")

print("\n=== APPLICATION PROBLEM 2: SPHERICAL BALLOON E = (x, 2y, 3z) ===")
print(f"Divergence (nabla . E) = 1 + 2 + 3 = {div_ball}")
print(f"Symbolic Net Electric Flux : {flux_ball_sym}")
print(f"For R = {R_val} m -> Exact Flux = {float(flux_ball_sym.subs(R_sym, R_val)):.4f}")
```

---

