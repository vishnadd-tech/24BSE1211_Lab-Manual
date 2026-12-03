## Experiment 2: Introducing Different Libraries of Python (`NumPy`, `SymPy`, `Matplotlib`)

### Aim
Introduce the scientific Python libraries `NumPy`, `SymPy`, and `Matplotlib` as effective computational tools for array manipulation, symbolic algebra/calculus, and mathematical visualization.

### Theory & Computational Context
* **Analytical Formulation:** Engineering mathematics requires two complementary modes of computation:

  1. **Symbolic Computer Algebra (`SymPy`):** Exact manipulation of algebraic expressions, analytical differentiation $\frac{df}{dx}$, indefinite/definite integration $\int f(x)\,dx$, limits $\lim_{x \to x_0} f(x)$, and Taylor series expansions $\sum_{n=0}^N \frac{f^{(n)}(0)}{n!}x^n$.
  2. **Vectorized Tensor & Array Computing (`NumPy`):** Discretizing continuous domains $[a, b]$ into $N$-point vectors $\mathbf{x} \in \mathbb{R}^N$ and 2D matrices $\mathbf{A} \in \mathbb{R}^{M \times N}$ to perform simultaneous element-wise operations without slow scalar loops.
* **Computational Bridge:** `SymPy` derives the exact closed-form mathematical formula, `sp.lambdify()` compiles that symbolic expression into a fast `NumPy` vector function, and `Matplotlib` renders the resulting curves, bar charts, and statistical histograms.

### Algorithm
* **Step 1:** Import `numpy as np`, `sympy as sp`, and `matplotlib.pyplot as plt`.
* **Step 2:** Create 1D and 2D `NumPy` arrays from lists and built-in functions (`zeros`, `ones`, `arange`, `linspace`), and perform element-wise arithmetic, trigonometric/exponential evaluations, reshaping, slicing, aggregations (`sum`, `mean`, `max`, `min`), and broadcasting.
* **Step 3:** Define symbolic variables in `SymPy` using `sp.symbols()`, and perform algebraic simplification (`sp.simplify`), expansion (`sp.expand`), and equation solving (`sp.Eq`, `sp.solve`).
* **Step 4:** Perform symbolic calculus operations in `SymPy`: differentiation (`sp.diff`), integration (`sp.integrate`), limits (`sp.limit`), and Taylor/Maclaurin series expansion (`sp.series`).
* **Step 5:** Generate and customize scientific plots in `Matplotlib`, including line plots, scatter plots, bar plots, histograms, and customized styled curves.

### Case
1. **NumPy:** Create 1D array `[1, 2, 3, 4, 5]` and 2D array `[[1, 2, 3], [4, 5, 6]]`; evaluate element-wise operations on `a = [1, 2, 3]` and `b = [4, 5, 6]`; compute $\sin([0, \pi/2, \pi])$, $e^a$, and $\sqrt{a}$; reshape `np.arange(6)` to `(2,3)`; slice and aggregate arrays; and broadcast a 1D array across a 2D array.
2. **SymPy:** Simplify and expand $x^2 + 2x + 1 = (x+1)^2$; solve $x^2 - 4 = 0$; differentiate and integrate $f(x) = \sin(x)e^x$; evaluate $\lim_{x \to 0} \frac{\sin x}{x}$; and compute the Maclaurin series of $e^x$ up to $O(x^6)$.
3. **Matplotlib:** Plot line and scatter data $x = [1, 2, 3, 4, 5], y = [2, 3, 5, 7, 11]$, categorical bar charts, and normal distribution histograms.

```{pyodide-python}
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

# ==========================================
# 1. Basic Usage of NumPy
# ==========================================
array_1d = np.array([1, 2, 3, 4, 5])
array_2d = np.array([[1, 2, 3], [4, 5, 6]])
zeros_arr = np.zeros((2, 3))
ones_arr = np.ones((2, 3))
range_array = np.arange(10)
linspace_array = np.linspace(0, 1, 5)

print("=== 1. NUMPY ARRAYS & OPERATIONS ===")
print("1D Array:", array_1d, "| Linspace Array:", linspace_array)
print("2D Array:\n", array_2d)

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print("Element-wise -> Add:", a + b, "| Sub:", a - b, "| Mul:", a * b, "| Div:", np.round(a / b, 3))

angles = np.array([0, np.pi / 2, np.pi])
print("Sine Values:", np.round(np.sin(angles), 4))
print("Exponential e^a:", np.round(np.exp(a), 4), "| Sqrt(a):", np.round(np.sqrt(a), 4))

reshaped_array = np.arange(6).reshape((2, 3))
indices = [0, 2, 4]
print("Element at index 2:", array_1d[2], "| Slice [1:4]:", array_1d[1:4], "| Fancy [0,2,4]:", array_1d[indices])
print(f"Aggregations -> Sum: {np.sum(array_1d)}, Mean: {np.mean(array_1d)}, Max: {np.max(array_1d)}, Min: {np.min(array_1d)}")
print("Broadcasted 2D + 1D:\n", array_2d + np.array([1, 2, 3]))

# ==========================================
# 2. Basic Usage of SymPy
# ==========================================
x, y = sp.symbols('x y')
expr = x**2 + 2*x + 1
eq = sp.Eq(x**2 - 4, 0)
f_calc = sp.sin(x) * sp.exp(x)

print("\n=== 2. SYMPY SYMBOLIC COMPUTATION ===")
print("Simplified:", sp.simplify(expr), "| Expanded (x+1)^2:", sp.expand((x + 1)**2))
print("Solutions of x^2 - 4 = 0:", sp.solve(eq, x))
print("Derivative of sin(x)*e^x:", sp.diff(f_calc, x))
print("Integral of sin(x)*e^x  :", sp.integrate(f_calc, x))
print("Limit of sin(x)/x -> 0  :", sp.limit(sp.sin(x) / x, x, 0))
print("Series of e^x (order 6) :", sp.series(sp.exp(x), x, 0, 6))

# ==========================================
# 3. Basic Usage of Matplotlib
# ==========================================
x_data = [1, 2, 3, 4, 5]
y_data = [2, 3, 5, 7, 11]
categories = ['A', 'B', 'C', 'D']
values = [4, 7, 1, 8]
np.random.seed(ROLL_SEED)
hist_data = np.random.randn(1000)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

axes[0].plot(x_data, y_data, color='green', marker='o', linestyle='dashed', linewidth=2, markersize=8)
axes[0].set_xlabel('x-axis'); axes[0].set_ylabel('y-axis'); axes[0].set_title('Customized Line & Scatter Plot')
axes[0].grid(True, alpha=0.3)

axes[1].bar(categories, values, color=['royalblue', 'teal', 'darkorange', 'crimson'])
axes[1].set_xlabel('Categories'); axes[1].set_ylabel('Values'); axes[1].set_title('Basic Bar Plot')

axes[2].hist(hist_data, bins=30, color='steelblue', edgecolor='white')
axes[2].set_xlabel('Value'); axes[2].set_ylabel('Frequency'); axes[2].set_title('Basic Histogram (N=1000)')

plt.tight_layout()
plt.show()
```

### Result and Discussion
Practiced vectorized array creation, slicing, and broadcasting in `NumPy`, exact symbolic differentiation, integration, limits, and series expansions in `SymPy`, and scientific plotting in `Matplotlib`.

---
https://colab.research.google.com/drive/1GkGxh2C2acLxFjDiLY3aQ-te-fckwOhM?usp=sharing
