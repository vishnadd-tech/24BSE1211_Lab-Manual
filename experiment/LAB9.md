## Experiment 9: Solve the Homogeneous Linear Differential Equation and Visualize (CO4)

### Aim
Find the solution of the homogeneous linear differential equation and plot the solution curve.

### Theory & Computational Context
* **Analytical Formulation:** A second-order homogeneous linear ODE with constant coefficients $a y'' + b y' + c y = 0$ is solved via the **Auxiliary (Characteristic) Equation** $am^2 + bm + c = 0$ with discriminant $\Delta = b^2 - 4ac$:
  * **Overdamped ($\Delta > 0$):** Distinct real roots $m_1 \neq m_2 \implies y_c(t) = C_1 e^{m_1 t} + C_2 e^{m_2 t}$.
  * **Critically Damped ($\Delta = 0$):** Repeated real root $m = -\frac{b}{2a} \implies y_c(t) = (C_1 + C_2 t)e^{mt}$.
  * **Underdamped ($\Delta < 0$):** Complex conjugate roots $m = -\alpha \pm i\omega_d \implies y_c(t) = e^{-\alpha t}(C_1 \cos\omega_d t + C_2 \sin\omega_d t)$.
  Linear independence of the fundamental basis $\{y_1, y_2\}$ is guaranteed by a non-vanishing **Wronskian** $W(y_1, y_2) = y_1 y_2' - y_2 y_1' \neq 0$.
* **Computational Bridge (CO4):** To solve $a y'' + b y' + c y = 0$ numerically, we convert the 2nd-order ODE into a 1st-order state-space system $\mathbf{u} = [y, y']^T$ where $\mathbf{u}' = \left[u_2, -\frac{b}{a}u_2 - \frac{c}{a}u_1\right]^T$, and step forward in time using the **4th-Order Runge-Kutta (`RK4`) Algorithm** ($O(h^4)$ global accuracy).

### Algorithm

* **Step 1:** Import the libraries `Sympy`, `Numpy`, and `Matplotlib`.
* **Step 2:** Define the symbolic variable $t$, function $y(t)$, and the homogeneous differential equation.
* **Step 3:** Solve the auxiliary equation and general differential equation using `sp.dsolve`.
* **Step 4:** Apply the initial conditions $y(0) = 1, y'(0) = -2$ to find the particular solution.
* **Step 5:** Calculate numerical solutions using `sp.lambdify` and verify against a 4th-Order Runge-Kutta (`RK4`) numerical integrator.
* **Step 6:** Plot the solution curve.

### Case
Solve the differential equation $y'' + 4y' + 4y = 0$, $y(0) = 1$, $y'(0) = -2$.

```{pyodide-python}
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

# Step 2 & 3: Define symbols, differential equation, and solve general solution
t, m = sp.symbols('t m', real=True)
y = sp.Function('y')(t)

aux_eq = m**2 + 4*m + 4
aux_roots = sp.solve(aux_eq, m)
y1, y2 = sp.exp(-2 * t), t * sp.exp(-2 * t)
wronskian_base = sp.simplify(y1 * sp.diff(y2, t) - y2 * sp.diff(y1, t))

diff_eq = sp.Eq(y.diff(t, 2) + 4 * y.diff(t) + 4 * y, 0)
sol = sp.dsolve(diff_eq, y)

# Step 4: Apply initial conditions y(0) = 1, y'(0) = -2
part_sol = sp.dsolve(diff_eq, y, ics={y.subs(t, 0): 1, y.diff(t).subs(t, 0): -2})

print("=== THEORY CHECKPOINT: HOMOGENEOUS BASE CASE y'' + 4y' + 4y = 0 ===")
print(f"1. Auxiliary Equation : {aux_eq} = 0 -> Repeated Root m = {aux_roots} (Critically Damped)")
print(f"2. Basis & Wronskian  : y1 = {y1}, y2 = {y2} | W(y1,y2) = {wronskian_base}")
print(f"3. General Solution   : {sol}")
print(f"4. Particular Solution: {part_sol}")

# Step 5: Calculate numeric solutions (and verify with CO4 4th-Order Runge-Kutta Solver)
def solve_ode_rk4(a_coeff, b_coeff, c_coeff, y0, v0, t_array):
    h = t_array[1] - t_array[0]
    state = np.zeros((len(t_array), 2))
    state[0] = [y0, v0]
    for i in range(len(t_array) - 1):
        def f_state(u):
            return np.array([u[1], -(b_coeff / a_coeff) * u[1] - (c_coeff / a_coeff) * u[0]])
        k1 = f_state(state[i])
        k2 = f_state(state[i] + 0.5 * h * k1)
        k3 = f_state(state[i] + 0.5 * h * k2)
        k4 = f_state(state[i] + h * k3)
        state[i + 1] = state[i] + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return state

f_num = sp.lambdify(t, part_sol.rhs, 'numpy')
t_vals = np.linspace(0, 10, 400)
t_rk4 = np.linspace(0, 10, 50)
rk4_sol = solve_ode_rk4(1.0, 4.0, 4.0, 1.0, -2.0, t_rk4)
print(f"5. Max Numerical RK4 Discretization Error: {np.max(np.abs(f_num(t_rk4) - rk4_sol[:, 0])):.2e}")

# Step 6: Plot the solution
plt.figure(figsize=(7, 3.8))
plt.plot(t_vals, f_num(t_vals), 'b-', linewidth=2, label='Exact y(t) = e^(-2t)')
plt.plot(t_rk4, rk4_sol[:, 0], 'ro', markersize=4, label='RK4 Numerical Nodes')
plt.xlabel('t'); plt.ylabel('y(t)')
plt.title("Solution of y'' + 4y' + 4y = 0")
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

### Result and Discussion
Evaluated the analytical and numerical `RK4` solution of the homogeneous linear differential equation $y'' + 4y' + 4y = 0$ with $y(0)=1, y'(0)=-2$, and plotted the solution curve.

### Application Problems

#### Application Problem 1: Mass-Spring-Damper System
**Problem Statement:**
Consider a simple mechanical system like a mass-spring-damper system. The mass $m$ is attached to a spring with a spring constant $k$ and a damper with a damping coefficient $c$. The system is subject to initial conditions but no external forces. The equation of motion for this system is a second-order homogeneous linear differential equation given by:
$$m\frac{d^2x}{dt^2} + c\frac{dx}{dt} + kx = 0$$
where $x(t)$ is the displacement of the mass as a function of time $t$. [Given $m = 1, c = 0.5, k = 2$].

* **(i)** Solve the differential equation for given initial conditions $x(0) = 1$ and $x'(0) = 0$.
* **(ii)** Plot the displacement and velocity over time for different values of $m, c,$ and $k$.

#### Application Problem 2: RLC Circuit Response
**Problem Statement:**
Consider a series RLC circuit consisting of a resistor ($R$), an inductor ($L$), and a capacitor ($C$) connected in series. The circuit is initially charged and then allowed to discharge without any external voltage source. The governing equation for the circuit is a second-order homogeneous linear differential equation:
$$L\frac{d^2q}{dt^2} + R\frac{dq}{dt} + \frac{1}{C}q = 0$$
where $q(t)$ is the charge on the capacitor as a function of time $t$. [Given $L = 1, R = 0.5, C = 2$].
* **(i)** Solve the differential equation for given initial conditions $q(0) = 1$ and $q'(0) = 0$.
* **(ii)** Plot the charge and current over time to understand the circuit's response during the discharge process.

```{pyodide-python}
# Application Problem 1: Mass-Spring-Damper (m=1, c=0.5, k=2, x(0)=1, x'(0)=0)
eq_msd = sp.Eq(y.diff(t, 2) + sp.Rational(1, 2) * y.diff(t) + 2 * y, 0)
roots_msd = sp.solve(m**2 + sp.Rational(1, 2)*m + 2, m)
sol_msd = sp.dsolve(eq_msd, y, ics={y.subs(t, 0): 1, y.diff(t).subs(t, 0): 0})

# Application Problem 2: RLC Circuit Discharge (L=1, R=0.5, C=2 => 1/C = 0.5, q(0)=1, q'(0)=0)
eq_rlc = sp.Eq(y.diff(t, 2) + sp.Rational(1, 2) * y.diff(t) + sp.Rational(1, 2) * y, 0)
roots_rlc = sp.solve(m**2 + sp.Rational(1, 2)*m + sp.Rational(1, 2), m)
sol_rlc = sp.dsolve(eq_rlc, y, ics={y.subs(t, 0): 1, y.diff(t).subs(t, 0): 0}) if False else sp.dsolve(eq_rlc, y, ics={y.subs(t, 0): 1, y.diff(t).subs(t, 0): 0})

print("=== APPLICATION 1: MASS-SPRING-DAMPER (m=1, c=0.5, k=2) ===")
print("Auxiliary Roots:", roots_msd)
print("(i) Exact Displacement x(t):", sol_msd.rhs)

print("\n=== APPLICATION 2: SERIES RLC DISCHARGE (L=1, R=0.5, C=2) ===")
print("Auxiliary Roots:", roots_rlc)
print("(i) Exact Capacitor Charge q(t):", sol_rlc.rhs)

# (ii) Numerical RK4 & Velocity/Current Overlay Plots
t_app = np.linspace(0, 15, 400)
t_pts = np.linspace(0, 15, 60)

x_msd_fn = sp.lambdify(t, sol_msd.rhs, 'numpy')
v_msd_fn = sp.lambdify(t, sp.diff(sol_msd.rhs, t), 'numpy')
rk4_msd = solve_ode_rk4(1.0, 0.5, 2.0, 1.0, 0.0, t_pts)

q_rlc_fn = sp.lambdify(t, sol_rlc.rhs, 'numpy')
i_rlc_fn = sp.lambdify(t, sp.diff(sol_rlc.rhs, t), 'numpy')
rk4_rlc = solve_ode_rk4(1.0, 0.5, 0.5, 1.0, 0.0, t_pts)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

ax1.plot(t_app, x_msd_fn(t_app), 'navy', linewidth=2, label='Displacement x(t)')
ax1.plot(t_pts, rk4_msd[:, 0], 'ro', markersize=3.5, label='RK4 x(t)')
ax1.plot(t_app, v_msd_fn(t_app), 'darkorange', linestyle='--', label="Velocity x'(t)")
ax1.set_title('Problem 1: Mass-Spring-Damper (m=1, c=0.5, k=2)')
ax1.set_xlabel('Time t (s)'); ax1.set_ylabel('Response'); ax1.grid(True, alpha=0.3); ax1.legend()

ax2.plot(t_app, q_rlc_fn(t_app), 'darkgreen', linewidth=2, label='Charge q(t)')
ax2.plot(t_pts, rk4_rlc[:, 0], 'ko', markersize=3.5, label='RK4 q(t)')
ax2.plot(t_app, i_rlc_fn(t_app), 'crimson', linestyle='--', label="Current i(t) = q'(t)")
ax2.set_title('Problem 2: Series RLC Discharge (L=1, R=0.5, C=2)')
ax2.set_xlabel('Time t (s)'); ax2.set_ylabel('Response'); ax2.grid(True, alpha=0.3); ax2.legend()

plt.tight_layout()
plt.show()
```

---

