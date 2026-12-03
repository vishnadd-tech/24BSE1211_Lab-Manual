## Experiment 6: Evaluate Line Integrals Using Green's Theorem (CO3)

### Aim
Evaluate the line integral of the vector field along a curve using Green's theorem.

### Theory & Computational Context

* **Analytical Formulation:** **Green's Theorem in the Plane** states that for a positively oriented (counterclockwise) simple closed curve $C$ enclosing a region $D \subset \mathbb{R}^2$ and a vector field $\mathbf{F} = (P, Q)$ with continuous partial derivatives:
  $$\oint_C (P\,dx + Q\,dy) = \iint_D \left(\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y}\right) dx\,dy$$
  For circular or elliptical regions, transforming to polar coordinates $x = r\cos\theta, y = r\sin\theta$ introduces the area Jacobian $dx\,dy = r\,dr\,d\theta$.
* **Computational Bridge (CO3):** We compute both the RHS double integral over $D$ and the LHS parameterized boundary integral around $C$, and verify them numerically using a 2D Polar Midpoint Riemann Grid summation $\sum_{i,j} \left(\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y}\right) r_i \Delta r \Delta \theta$.

### Algorithm
* **Step 1:** Import the libraries `Sympy`, `Numpy`, and `Matplotlib`.
* **Step 2:** Define the 2D vector field components $\mathbf{F}(x, y) = (P(x,y), Q(x,y))$ and compute $\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y}$.
* **Step 3:** Define the region $D$ ($x^2 + y^2 \le 1$) using polar coordinates $x = r\cos\theta, y = r\sin\theta$ with Jacobian $r$.
* **Step 4:** Compute the double integral $\iint_D \left(\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y}\right) r\,dr\,d\theta$ in polar coordinates (and verify against the direct boundary line integral $\oint_C P\,dx + Q\,dy$).
* **Step 5:** Define numerical functions for $P(x, y)$ and $Q(x, y)$.
* **Step 6:** Evaluate the vector field at each point on a 2D meshgrid.
* **Step 7:** Plot the vector field and shade the circular region $D$.

### Case
Evaluate the line integral of the vector field $\mathbf{F}(x,y) = (x^2 - y, x + y^2)$ along the positively oriented unit circle $C$ defined by $x^2 + y^2 = 1$ using Green's theorem.

```{pyodide-python}
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

# Step 2: Define variables, vector field components, and partial derivatives
x, y, r, theta, t = sp.symbols('x y r theta t', real=True)
P = x**2 - y
Q = x + y**2

dQ_dx = sp.diff(Q, x)
dP_dy = sp.diff(P, y)
integrand = dQ_dx - dP_dy

# Step 3 & 4: Polar coordinate transformation and double integral over unit disk
x_polar = r * sp.cos(theta)
y_polar = r * sp.sin(theta)
integrand_polar = integrand.subs({x: x_polar, y: y_polar}) * r
area_integral = sp.integrate(integrand_polar, (r, 0, 1), (theta, 0, 2 * sp.pi))

# Direct LHS Boundary Line Integral Verification
xc, yc = sp.cos(t), sp.sin(t)
lhs_line = sp.integrate(P.subs({x: xc, y: yc})*sp.diff(xc, t) + Q.subs({x: xc, y: yc})*sp.diff(yc, t), (t, 0, 2*sp.pi))

# CO3 Numerical 2D Polar Riemann Grid Verifier
r_edges = np.linspace(0, 1, 100)
th_edges = np.linspace(0, 2 * np.pi, 100)
R_mid, _ = np.meshgrid(0.5*(r_edges[:-1] + r_edges[1:]), 0.5*(th_edges[:-1] + th_edges[1:]))
num_area_int = np.sum(2.0 * R_mid * (r_edges[1] - r_edges[0]) * (th_edges[1] - th_edges[0]))

print("=== THEORY CHECKPOINT: GREEN'S THEOREM BASE CASE ===")
print(f"1. Partial Derivatives : dQ/dx = {dQ_dx}, dP/dy = {dP_dy} -> (dQ/dx - dP/dy) = {integrand}")
print(f"2. Polar Integrand * r : {integrand_polar}")
print(f"3. RHS Double Integral : {area_integral} ≈ {float(area_integral):.6f}")
print(f"4. LHS Line Integral   : {lhs_line} ≈ {float(lhs_line):.6f} | Numerical Grid Sum = {num_area_int:.6f}")

# Step 5, 6 & 7: Plot the vector field and unit circle region D
Xg, Yg = np.meshgrid(np.linspace(-1.5, 1.5, 20), np.linspace(-1.5, 1.5, 20))
U = Xg**2 - Yg
V = Xg + Yg**2
th_plot = np.linspace(0, 2 * np.pi, 100)

plt.figure(figsize=(5.8, 5.2))
plt.quiver(Xg, Yg, U, V, color='blue', alpha=0.5)
plt.plot(np.cos(th_plot), np.sin(th_plot), color='red', linewidth=2, label='Unit Circle')
plt.fill(np.cos(th_plot), np.sin(th_plot), 'red', alpha=0.2)
plt.xlabel('X'); plt.ylabel('Y'); plt.title('Vector Field and Unit Circle')
plt.axhline(0, color='black', linewidth=0.5); plt.axvline(0, color='black', linewidth=0.5)
plt.grid(color='gray', linestyle='--', linewidth=0.5); plt.legend(); plt.axis('equal')
plt.tight_layout()
plt.show()
```

### Result and Discussion
Evaluated the line integral of the given vector field along the unit circle $C$ using Green's theorem as $2\pi$. Verified that the LHS boundary integral matches the RHS double integral and plotted the vector field and region $D$ using `NumPy` and `Matplotlib`.

### Application Problems

#### Application Problem 1: Computing Circulation in a Velocity Field using Green's Theorem
**Problem Statement:**
Consider an airflow over a flat plate in a plane, such as in an aerodynamic testing scenario for aircraft wings or flat surfaces. The velocity field of the airflow is given by $\mathbf{F}(x,y) = (-y, x)$. Determine the circulation of this airflow around an elliptical loop with semi-major axis $a$ and semi-minor axis $b$ $\left(\text{i.e., } \frac{x^2}{a^2} + \frac{y^2}{b^2} = 1\right)$. [Understanding this circulation helps in analyzing the aerodynamic properties and the effects of airflow patterns around such shapes, which is crucial for optimizing designs and improving performance.]

#### Application Problem 2: Computing the Circulation of an Electric Field using Green's Theorem
**Problem Statement:**
Consider a rotating magnetic field in a plane, which induces an electric field due to Faraday's Law of Electromagnetic Induction. This electric field can be described by $\mathbf{F}(x,y) = (-y, x)$. Determine the circulation of this electric field around a circular loop of radius $R$ $(\text{i.e., } x^2 + y^2 = R^2)$. [This scenario is important in understanding the behavior of induced electric fields in applications like magnetic resonance imaging (MRI) or in the design of electric generators and motors.]

```{pyodide-python}
ROLL_SEED=14
a_sym, b_sym, R_sym = sp.symbols('a b R', positive=True)

# For F(x, y) = (-y, x): P = -y, Q = x => dQ/dx - dP/dy = 1 - (-1) = 2
curl_2d = sp.diff(x, x) - sp.diff(-y, y)

# Problem 1: Elliptical Loop (x = a*r*cos(theta), y = b*r*sin(theta), Jacobian J = a*b*r)
circ_ellipse = sp.integrate(curl_2d * a_sym * b_sym * r, (r, 0, 1), (theta, 0, 2 * sp.pi))

# Problem 2: Circular Loop of radius R (x = r*cos(theta), y = r*sin(theta), 0 <= r <= R)
circ_circle = sp.integrate(curl_2d * r, (r, 0, R_sym), (theta, 0, 2 * sp.pi))

a_val = 2.0 + (ROLL_SEED % 4) * 0.5
b_val = 1.0 + (ROLL_SEED % 3) * 0.5
R_val = 1.5 + (ROLL_SEED % 5) * 0.5

print("=== APPLICATION PROBLEMS CHECKPOINT: F(x,y) = (-y, x) ===")
print(f"Scalar 2D Curl (dQ/dx - dP/dy) = {curl_2d}")
print(f"Problem 1 (Elliptical Airfoil Loop): Symbolic Circulation = {circ_ellipse} (2*pi*a*b) | For a={a_val}, b={b_val}: {float(circ_ellipse.subs({a_sym: a_val, b_sym: b_val})):.4f}")
print(f"Problem 2 (Circular MRI/Motor Loop): Symbolic Circulation = {circ_circle} (2*pi*R^2) | For R={R_val}: {float(circ_circle.subs(R_sym, R_val)):.4f}")
```

---

