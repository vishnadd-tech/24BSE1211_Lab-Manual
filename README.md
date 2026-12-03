## Institutional Overview & Course Outcomes {.unnumbered}

### Vision & Mission
* **Vision:** To become a globally recognised dynamic institution fostering excellence in education, research and innovation leading to a sustainable and progressive society, while upholding a value system with trust and empowerment at all levels.
* **Mission:**
  * Transform adults into professionals capable of augmenting positive change.
  * Inculcate confidence and commitment by ensuring holistic development.
  * Create an ecosystem that fosters advances in technology, research and innovation.

### Course Outcomes (COs) & OBE Compliance Matrix

| Code | Course Outcome Description | Theory Checkpoint Output | Numerical Algorithm Implemented (CO Mandate) | PO Mapping |
| :--- | :--- | :--- | :--- | :--- |
| **CO1** | Apply the concepts of vector differentiation to compute gradients, divergence, and curl of vector fields and use computational mathematics to implement vector differentiation algorithms. | Symbolic $\nabla f$, $\nabla \cdot \mathbf{F}$, $\nabla \times \mathbf{F}$ | Central Finite-Difference Stencil ($O(h^2)$) | PO1(3), PO2(3), PO4(2), PO5(3), PO9(1) |
| **CO2** | Apply the concept of vector line integrals and their applications in calculating work, flux, and circulation along curves in vector fields, and implement algorithms to analyze results graphically and numerically. | Parameterized $\mathbf{F}(\mathbf{r}(t))\cdot \mathbf{r}'(t)$ & Conservative Test | Composite Trapezoidal Quadrature | PO1(3), PO2(3), PO4(2), PO5(3), PO9(1) |
| **CO3** | Apply vector integral theorems such as Green's theorem, Stokes' theorem, and the Divergence theorem in 3D space using symbolic and numerical discretization techniques. | Normal vector $\mathbf{r}_u \times \mathbf{r}_v$, Polar & Spherical Jacobians | 2D/3D Midpoint Riemann Cell Summation (LHS vs. RHS) | PO1(3), PO2(3), PO4(2), PO5(3), PO9(1) |
| **CO4** | Solve homogeneous linear ordinary differential equations (ODEs) with constant coefficients analytically and implement numerical time-stepping algorithms. | Auxiliary Roots $m_1, m_2$, Complementary $y_c(t)$, Wronskian $W$ | 4th-Order Runge-Kutta (`RK4`) State-Space Solver | PO1(3), PO2(3), PO4(2), PO5(3), PO9(1) |
| **CO5** | Apply variation of parameters, operator methods, and numerical integrators to solve non-homogeneous linear ODEs modeling forced engineering systems. | Operator $\frac{1}{f(D)}$ & Wronskian Particular Integral $y_p(t)$ | Forced `RK4` Integrator & Resonance Error Profiler | PO1(3), PO2(3), PO4(2), PO5(3), PO9(1) |

---
