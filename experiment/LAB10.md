## Experiment 10: Solve the Non-Homogeneous Linear Differential Equation and Visualize (CO5)

### Aim
Find the solution of the non-homogeneous linear differential equation and plot the solution curve.

### Theory & Computational Context
* **Analytical Formulation:** The general solution of a non-homogeneous linear ODE $y'' + p y' + q y = r(t)$ is the superposition of the transient **Complementary Function** $y_c(t)$ and the forced **Particular Integral** $y_p(t)$:
  $$y(t) = y_c(t) + y_p(t)$$
  1. **Inverse Operator Method:** $y_p(t) = \frac{1}{f(D)}r(t)$. In the **Case of Failure (Resonance)** where $f(D)\cos(\omega t) = 0$ (as in $y'' + y = \cos t$), we multiply by $t$ and differentiate the operator denominator: $y_p(t) = t\frac{1}{f'(D)}\cos(\omega t) = \frac{t}{2}\sin t$.
  2. **Variation of Parameters (Wronskian Method):** Using the homogeneous basis $\{y_1, y_2\}$ and Wronskian $W = y_1 y_2' - y_2 y_1'$:
     $$y_p(t) = -y_1(t)\int \frac{y_2(t)r(t)}{W}\,dt + y_2(t)\int \frac{y_1(t)r(t)}{W}\,dt$$
* **Computational Bridge (CO5):** Analytical decomposition into $y_c(t)$ and $y_p(t)$ is paired with a non-autonomous **Forced 4th-Order Runge-Kutta (`RK4`) Solver** $\mathbf{u}'(t) = \left[u_2, \frac{1}{m}(F(t) - c u_2 - k u_1)\right]^T$, which integrates any arbitrary forcing function $F(t)$ numerically.

### Algorithm
* **Step 1:** Import the libraries `Sympy`, `Numpy`, and `Matplotlib`.
* **Step 2:** Define the non-homogeneous differential equation $y'' + y = \cos t$.
* **Step 3:** Solve the differential equation analytically (extracting $y_c$, $y_p$ via Variation of Parameters / Operator method, and `sp.dsolve`).
* **Step 4:** Apply the initial conditions $y(0) = 1, y'(0) = 1$.
* **Step 5:** Calculate numerical solutions using `sp.lambdify` and verify against a forced 4th-Order Runge-Kutta (`RK4`) solver.
* **Step 6:** Plot the solution curve.

### Case
Solve the differential equation $y'' + y = \cos t$, $y(0) = 1$, $y'(0) = 1$.

```{pyodide-python}
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

# Step 2, 3 & 4: Define ODE, compute Wronskian Variation of Parameters, and solve IVP
t = sp.symbols('t', real=True)
y = sp.Function('y')(t)

y1, y2 = sp.cos(t), sp.sin(t)
r_rhs = sp.cos(t)
W = sp.simplify(y1 * sp.diff(y2, t) - y2 * sp.diff(y1, t))
u1 = -sp.integrate((y2 * r_rhs) / W, t)
u2 =  sp.integrate((y1 * r_rhs) / W, t)
yp_wronskian = sp.simplify(u1 * y1 + u2 * y2)

diff_eq = sp.Eq(y.diff(t, 2) + y, sp.cos(t))
gen_sol = sp.dsolve(diff_eq, y)
part_sol = sp.dsolve(diff_eq, y, ics={y.subs(t, 0): 1, y.diff(t).subs(t, 0): 1})

print("=== THEORY CHECKPOINT: NON-HOMOGENEOUS BASE CASE y'' + y = cos(t) ===")
print(f"1. Complementary Basis : y1 = cos(t), y2 = sin(t) | Wronskian W = {W}")
print(f"2. Particular Integral : yp(t) = {yp_wronskian} (Case of Failure / Pure Resonance!)")
print(f"3. General Solution    : {gen_sol}")
print(f"4. Particular IVP Sol  : {part_sol}")

# Step 5: Calculate numeric solutions and CO5 Forced RK4 Verifier
def solve_forced_rk4(m_c, c_c, k_c, force_fn, y0, v0, t_array):
    h = t_array[1] - t_array[0]
    state = np.zeros((len(t_array), 2))
    state[0] = [y0, v0]
    for i in range(len(t_array) - 1):
        ti = t_array[i]
        def f_state(t_now, u):
            return np.array([u[1], (force_fn(t_now) - c_c * u[1] - k_c * u[0]) / m_c])
        k1 = f_state(ti, state[i])
        k2 = f_state(ti + 0.5*h, state[i] + 0.5*h*k1)
        k3 = f_state(ti + 0.5*h, state[i] + 0.5*h*k2)
        k4 = f_state(ti + h, state[i] + h*k3)
        state[i + 1] = state[i] + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return state

t_vals = np.linspace(0, 10, 400)
t_rk4 = np.linspace(0, 10, 60)
rk4_res = solve_forced_rk4(1.0, 0.0, 1.0, np.cos, 1.0, 1.0, t_rk4)
f_res_exact = sp.lambdify(t, part_sol.rhs, 'numpy')

# Step 6: Plot the solution
plt.figure(figsize=(7.5, 3.8))
plt.plot(t_vals, f_res_exact(t_vals), 'crimson', linewidth=2, label='Exact y(t)')
plt.plot(t_rk4, rk4_res[:, 0], 'ko', markersize=3.5, label='Forced RK4 Nodes')
plt.xlabel('t'); plt.ylabel('y(t)')
plt.title("Solution of y'' + y = cos(t)")
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

### Result and Discussion
Evaluated the analytical and numerical `RK4` solution of the non-homogeneous linear differential equation $y'' + y = \cos t$ with $y(0)=1, y'(0)=1$, and plotted the secular resonance solution curve.

### Application Problems

#### Application Problem 1: Forced Vibration of a Mass-Spring-Damper System
**Problem Statement:**
Consider a mass-spring-damper system that is subjected to an external periodic force. The system is described by the second-order non-homogeneous linear differential equation. The goal is to analyze the forced vibrations of the system and understand the effect of the external force on the system's behavior. The equation of motion for the mass ($m$) subjected to a spring ($k$) and a damper ($c$), along with an external forcing function $F(t)$, is given by:
$$m\frac{d^2x}{dt^2} + c\frac{dx}{dt} + kx = F(t)$$
where $x(t)$ is the displacement of the mass as a function of time $t$. [Given $m = 1, c = 0.5, k = 2, F(t) = \cos t$].

* **(i)** Solve the differential equation for given initial conditions $x(0) = 1$ and $x'(0) = 0$.
* **(ii)** Plot the displacement and velocity over time to understand the system's response under the external force.

#### Application Problem 2: RLC Circuit with AC Source
**Problem Statement:**
Consider a series RLC circuit consisting of a resistor ($R$), an inductor ($L$), and a capacitor ($C$) connected in series. The circuit is driven by an alternating current (AC) voltage source. The goal is to analyze the voltage response across the components and understand the behavior of the circuit under the influence of the AC source. The voltage across the RLC circuit is governed by the second-order non-homogeneous linear differential equation:
$$L\frac{d^2q}{dt^2} + R\frac{dq}{dt} + \frac{1}{C}q = V(t)$$
where $q(t)$ is the charge on the capacitor as a function of time $t$, and $V(t)$ is the external voltage source given by $V(t) = 10\cos(50t)$. [Given $L = 1, R = 100, C = 0.01$].

* **(i)** Solve the differential equation for given initial conditions $q(0) = 0$ and $q'(0) = 0$.
* **(ii)** Plot the charge and current over time to understand the circuit's response under the AC voltage source.

```{pyodide-python}
# Problem 1: Forced Mass-Spring-Damper (m=1, c=0.5, k=2, F(t)=cos(t), x(0)=1, x'(0)=0)
eq_f_msd = sp.Eq(y.diff(t, 2) + sp.Rational(1, 2) * y.diff(t) + 2 * y, sp.cos(t))
sol_f_msd = sp.dsolve(eq_f_msd, y, ics={y.subs(t, 0): 1, y.diff(t).subs(t, 0): 0})
xp_msd = sp.Rational(4, 5) * sp.cos(t) + sp.Rational(2, 5) * sp.sin(t)
xc_msd = sp.simplify(sol_f_msd.rhs - xp_msd)

# Problem 2: AC Driven Series RLC Circuit (L=1, R=100, C=0.01 => 1/C=100, V(t)=10*cos(50t), q(0)=0, q'(0)=0)
eq_ac_rlc = sp.Eq(y.diff(t, 2) + 100 * y.diff(t) + 100 * y, 10 * sp.cos(50 * t))
sol_ac_rlc = sp.dsolve(eq_ac_rlc, y, ics={y.subs(t, 0): 0, y.diff(t).subs(t, 0): 0})
qp_rlc = (-2400 * sp.cos(50 * t) + 5000 * sp.sin(50 * t)) / (2400**2 + 5000**2) * 10
qc_rlc = sp.simplify(sol_ac_rlc.rhs - qp_rlc)

print("=== APPLICATION 1: FORCED MASS-SPRING-DAMPER (m=1, c=0.5, k=2, F=cos t) ===")
print("1. Steady-State Particular Integral xp(t) :", xp_msd)
print("2. Transient Complementary Function xc(t) :", xc_msd)
print("3. Total Solution x(t) = xc(t) + xp(t)    :", sol_f_msd.rhs)

print("\n=== APPLICATION 2: AC RLC CIRCUIT (L=1, R=100, C=0.01, V=10*cos(50t)) ===")
print("1. Steady-State Particular Integral qp(t) :", qp_rlc)
print("2. Transient Complementary Function qc(t) :", qc_rlc)

# (ii) Numerical Evaluation & Plotting (Displacement/Velocity and Charge/Current)
t_msd = np.linspace(0, 20, 500)
t_msd_rk4 = np.linspace(0, 20, 100)
rk4_f_msd = solve_forced_rk4(1.0, 0.5, 2.0, np.cos, 1.0, 0.0, t_msd_rk4)
x_f_fn = sp.lambdify(t, sol_f_msd.rhs, 'numpy')
v_f_fn = sp.lambdify(t, sp.diff(sol_f_msd.rhs, t), 'numpy')

t_ac = np.linspace(0, 0.6, 500)
t_ac_rk4 = np.linspace(0, 0.6, 120)
rk4_ac_rlc = solve_forced_rk4(1.0, 100.0, 100.0, lambda tau: 10.0 * np.cos(50.0 * tau), 0.0, 0.0, t_ac_rk4)
q_ac_fn = sp.lambdify(t, sol_ac_rlc.rhs, 'numpy')
i_ac_fn = sp.lambdify(t, sp.diff(sol_ac_rlc.rhs, t), 'numpy')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

ax1.plot(t_msd, x_f_fn(t_msd), 'navy', linewidth=2, label='Exact x(t)')
ax1.plot(t_msd_rk4, rk4_f_msd[:, 0], 'go', markersize=3, label='RK4 x(t)')
ax1.plot(t_msd, v_f_fn(t_msd), 'darkorange', linestyle='--', alpha=0.8, label="Velocity x'(t)")
ax1.set_title('Problem 1: Forced Mass-Spring-Damper')
ax1.set_xlabel('Time t (s)'); ax1.set_ylabel('Displacement / Velocity'); ax1.grid(True, alpha=0.3); ax1.legend()

ax2.plot(t_ac, q_ac_fn(t_ac) * 100, 'purple', linewidth=2, label='100 * Charge q(t) [C]')
ax2.plot(t_ac_rk4, rk4_ac_rlc[:, 0] * 100, 'ro', markersize=3, label='RK4 100*q(t)')
ax2.plot(t_ac, i_ac_fn(t_ac), 'teal', linestyle='--', alpha=0.85, label="Current i(t) = q'(t) [A]")
ax2.set_title('Problem 2: AC RLC Circuit Response (50 rad/s)')
ax2.set_xlabel('Time t (s)'); ax2.set_ylabel('Amplitude'); ax2.grid(True, alpha=0.3); ax2.legend()

plt.tight_layout()
plt.show()
```
