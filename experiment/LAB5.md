## Experiment 5: Calculate and Visualize Line Integrals (CO2)

### Aim
Evaluate the line integral of the vector field along a parametrized curve.

### Theory & Computational Context
* **Analytical Formulation:** The work done by a force field $\mathbf{F}(x, y, z) = (P, Q, R)$ along a smooth parametrized curve $C: \mathbf{r}(t) = x(t)\mathbf{i} + y(t)\mathbf{j} + z(t)\mathbf{k}$ for $a \le t \le b$ is given by the tangential line integral:
  $$W = \int_C \mathbf{F} \cdot d\mathbf{r} = \int_a^b \mathbf{F}(\mathbf{r}(t)) \cdot \frac{d\mathbf{r}}{dt}\,dt = \int_a^b \left(P\frac{dx}{dt} + Q\frac{dy}{dt} + R\frac{dz}{dt}\right) dt$$
  If $\nabla \times \mathbf{F} = \mathbf{0}$ (conservative field, $\mathbf{F} = \nabla \phi$), the line integral is path-independent and equals $\phi(\mathbf{r}(b)) - \phi(\mathbf{r}(a))$.

* **Computational Bridge (CO2):** `SymPy` substitutes $\mathbf{r}(t)$ into $\mathbf{F}$, computes the tangent velocity $\mathbf{r}'(t)$, and integrates symbolically. Numerically, we discretize $[a, b]$ into $N$ intervals and apply **Composite Trapezoidal Quadrature** (`np.trapz`) to verify the integral to $O(\Delta t^2)$ accuracy.

### Algorithm
* **Step 1:** Import the libraries `Sympy`, `Numpy`, and `Matplotlib`.
* **Step 2:** Define the vector field $\mathbf{F}(x, y, z) = (P, Q, R)$.
* **Step 3:** Define the parametrized curve $\mathbf{r}(t) = (x(t), y(t), z(t))$.
* **Step 4:** Substitute the parametrized curve into the vector field to obtain $\mathbf{F}(\mathbf{r}(t))$.
* **Step 5:** Compute the derivative $\frac{d\mathbf{r}}{dt}$ with respect to $t$.
* **Step 6:** Compute the dot product $\mathbf{F}(\mathbf{r}(t)) \cdot \frac{d\mathbf{r}}{dt}$.
* **Step 7:** Integrate the dot product over the interval $[a, b]$ (and verify via numerical quadrature).
* **Step 8:** Convert the symbolic vector field into a numerical function using `sp.lambdify`.
* **Step 9:** Evaluate the vector field at each grid point.
* **Step 10:** Plot the 3D vector field and the parametrized curve $\mathbf{r}(t)$.

### Case
Evaluate the line integral of the vector field $\mathbf{F}(x,y,z) = (xy, yz, zx)$ along the curve $\mathbf{r}(t) = (\sin t, \cos t, t)$ for $0 \le t \le \pi$.

```{pyodide-python}
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

# Step 1, 2 & 3: Define parameters, vector field F, and parameterized curve r(t)
t, x, y, z = sp.symbols('t x y z')
P, Q, R = x * y, y * z, z * x
F = sp.Matrix([P, Q, R])

x_t, y_t, z_t = sp.sin(t), sp.cos(t), t
r_t = sp.Matrix([x_t, y_t, z_t])

# Step 4, 5, 6 & 7: Substitute r(t), differentiate, take dot product, and integrate
F_r_t = F.subs({x: x_t, y: y_t, z: z_t})
dr_t = sp.diff(r_t, t)
integrand = sp.simplify(F_r_t.dot(dr_t))
line_integral = sp.integrate(integrand, (t, 0, sp.pi))

# CO2 Numerical Trapezoidal Quadrature Verifier
t_vals = np.linspace(0, np.pi, 400)
trapz_val = np.trapz(sp.lambdify(t, integrand, 'numpy')(t_vals), t_vals)

print("=== THEORY CHECKPOINT: BASE CASE LINE INTEGRAL ===")
print("1. Parameterized F(r(t)) :", list(F_r_t))
print("2. Tangent Vector dr/dt  :", list(dr_t))
print("3. Integrand F(r(t)).dr  :", integrand)
print(f"4. Exact Line Integral   : {line_integral} ≈ {float(line_integral):.8f}")
print(f"5. Numerical Trapezoidal : {trapz_val:.8f} | Error = {abs(float(line_integral) - trapz_val):.2e}")

# Step 8, 9 & 10: Evaluate vector field on 3D grid and plot with curve r(t)
F_func = sp.lambdify((x, y, z), (P, Q, R), 'numpy')
X, Y, Z = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(-1, 1, 6), np.linspace(0, np.pi, 6))
U, V, W = F_func(X, Y, Z)

fig = plt.figure(figsize=(7, 4.8))
ax = fig.add_subplot(111, projection='3d')
ax.quiver(X, Y, Z, U, V, W, length=0.2, normalize=True, color='blue', alpha=0.5)
ax.plot(np.sin(t_vals), np.cos(t_vals), t_vals, color='red', linewidth=2.5, label='Curve r(t)')
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
ax.set_title('Vector Field and Parameterized Curve')
ax.legend()
plt.tight_layout()
plt.show()
```

### Result and Discussion
Evaluated the line integral of the given vector field $\mathbf{F}(x,y,z) = (xy, yz, zx)$ along the parametrized helix $\mathbf{r}(t) = (\sin t, \cos t, t)$ for $0 \le t \le \pi$, verified it numerically via composite trapezoidal quadrature, and plotted the 3D vector field and curve using `NumPy` and `Axes3D`.

### Application Problems

#### Application Problem 1: Work Done by a Force Field on a Particle
**Problem Statement:**
Consider a particle moving along a curve $C$ in a force field $\mathbf{F}$. The force field $\mathbf{F}$ is given by: $\mathbf{F}(x,y,z) = (2xy, x^2 - y^2, z)$. The particle moves along the curve $C$ parameterized by: $\mathbf{r}(t) = (t, t^2, t^3)$ for $0 \le t \le 1$. Determine the work done by the force field on the particle as it moves along the curve $C$.

#### Application Problem 2: Work Done by an Electric Field on a Moving Charge
**Problem Statement:**
Consider a charged particle moving along a path $C$ in an electric field $\mathbf{E}$. The electric field $\mathbf{E}$ is given by: $\mathbf{E}(x,y,z) = (yz, xz, xy)$. The particle moves along the curve $C$ parameterized by: $\mathbf{r}(t) = (t, t^2, t^3)$ for $0 \le t \le 1$. Determine the work done by the electric field on the charged particle as it moves along the curve $C$.

```{pyodide-python}
r_curve = sp.Matrix([t, t**2, t**3])
dr_curve = sp.diff(r_curve, t)
subs_map = {x: t, y: t**2, z: t**3}

# Application Problem 1: Force Field F = (2xy, x^2 - y^2, z)
F_part = sp.Matrix([2 * x * y, x**2 - y**2, z])
integrand_F = sp.expand(F_part.subs(subs_map).dot(dr_curve))
work_F_exact = sp.integrate(integrand_F, (t, 0, 1))

# Application Problem 2: Electric Field E = (yz, xz, xy)
E_charge = sp.Matrix([y * z, x * z, x * y])
curl_E = sp.Matrix([
    sp.diff(E_charge[2], y) - sp.diff(E_charge[1], z),
    sp.diff(E_charge[0], z) - sp.diff(E_charge[2], x),
    sp.diff(E_charge[1], x) - sp.diff(E_charge[0], y)
])
integrand_E = sp.expand(E_charge.subs(subs_map).dot(dr_curve))
work_E_exact = sp.integrate(integrand_E, (t, 0, 1))

t_num = np.linspace(0, 1, 500)
work_F_num = np.trapz(sp.lambdify(t, integrand_F, 'numpy')(t_num), t_num)
work_E_num = np.trapz(sp.lambdify(t, integrand_E, 'numpy')(t_num), t_num)

print("=== APPLICATION PROBLEM 1: WORK DONE BY FORCE FIELD F = (2xy, x^2 - y^2, z) ===")
print("Parameterized Integrand F(r(t)).r'(t) =", integrand_F)
print(f"Exact Work Done = {work_F_exact} ({float(work_F_exact):.6f} J) | Numerical Quadrature = {work_F_num:.6f} J")

print("\n=== APPLICATION PROBLEM 2: WORK DONE BY ELECTRIC FIELD E = (yz, xz, xy) ===")
print("Curl of E =", list(curl_E), "-> Conservative Field (Potential phi = x*y*z)")
print("Parameterized Integrand E(r(t)).r'(t) =", integrand_E)
print(f"Exact Work Done = {work_E_exact} ({float(work_E_exact):.6f} J) | Numerical Quadrature = {work_E_num:.6f} J")
```

---

https://colab.research.google.com/drive/1QVQBJeBAc_T5v7wZoM72nV2S5fok-Fa1#scrollTo=tYvZ1qfCGLMi
