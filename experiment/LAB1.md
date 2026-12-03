## Experiment 1: Introducing Python as a Tool for Computational Mathematics

### Aim
Introduce Python as an effective programming tool for computational mathematics, covering basic arithmetic operations, variables and data types, lists, loops, conditional statements, functions, user input, file operations, and exception handling.

### Theory & Computational Context
* **Analytical Formulation:** Mathematical algorithms rely on four foundational computational structures: scalar arithmetic over $\mathbb{Z}$ and $\mathbb{R}$, ordered sequences $\{a_n\}_{n=0}^{N-1}$, iterative recurrence relations $S_N = \sum_{k=0}^{N-1} a_k$, and piecewise conditional branching (such as classifying roots via the discriminant $\Delta = b^2 - 4ac$).
* **Computational Bridge:** In Python, mathematical variables map to typed objects (`int`, `float`, `str`), sequences map to mutable `list` structures, and iterative summation or root-finding maps to `for`/`while` loops and `def` functions. Exception handling (`try-except`) guards numerical pipelines against singular operations such as division by zero ($1/0$).

### Algorithm
* **Step 1:** Execute a basic `print()` statement (`Hello, World!`) to verify the Python interpreter.
* **Step 2:** Define numerical variables $a$ and $b$ and perform addition, subtraction, multiplication, and division.
* **Step 3:** Declare variables of different data types (`int`, `float`, `str`) and inspect their values.
* **Step 4:** Create a Python list, access elements by index, append a new element, and remove an existing element.
* **Step 5:** Implement iterative control structures using `for` and `while` loops.
* **Step 6:** Implement conditional branching (`if`, `elif`, `else`) to classify numerical values.
* **Step 7:** Define and invoke reusable Python functions with input arguments and return values.
* **Step 8:** Perform file read/write operations (`open`, `write`, `read`) and handle runtime exceptions (`ZeroDivisionError`) using `try-except-finally` blocks.

### Case
Write and execute foundational Python programs demonstrating: (1) Hello World, (2) Basic Arithmetic Operations ($a=5, b=3$), (3) Variables and Data Types ($x=10, y=3.14, z=\text{"Python"}$), (4) List creation and manipulation (`fruits = ["apple", "banana", "cherry"]`), (5) `for` and `while` loops, (6) `if-elif-else` conditional statements, (7) Function definition and calling, (8) File reading and writing (`example.txt`), and (9) Exception handling for division by zero ($10/0$).

```{pyodide-python}
# Student Identification Seed (Enter last 2 digits of your Roll Number)
ROLL_SEED = 42  # Modify this value (e.g., 01 to 99)

# 1. Hello World
print("1. Hello, World!")

# 2. Basic Arithmetic Operations
a = 5
b = 3
print(f"2. Arithmetic (a={a}, b={b}) -> Addition: {a + b} | Subtraction: {a - b} | Multiplication: {a * b} | Division: {a / b:.4f}")

# 3. Variables and Data Types
x = 10
y = 3.14
z = "Python"
print(f"3. Data Types -> Integer: {x} | Float: {y} | String: {z}")

# 4. Lists: Creating, accessing, adding, and removing elements
fruits = ["apple", "banana", "cherry"]
print("4. Initial List:", fruits, "| First fruit:", fruits[0])
fruits.append("orange")
print("   Updated list after append:", fruits)
fruits.remove("banana")
print("   List after removal:", fruits)

# 5. Loops: For loop and While loop
for_iters = [i for i in range(5)]
print("5. For loop iterations:", for_iters)
count = 0
while_iters = []
while count < 5:
    while_iters.append(count)
    count += 1
print("   While loop iterations:", while_iters)

# 6. Conditional Statements (if, elif, else)
number = 7 + (ROLL_SEED % 5)
if number > 0:
    print(f"6. Conditional Check ({number}): Positive number")
elif number == 0:
    print("6. Conditional Check: Zero")
else:
    print("6. Conditional Check: Negative number")

# 7. Functions: Defining and calling functions
def greet(name):
    return "Hello, " + name

print("7. Function Calls:", greet("Alice"), "|", greet("Bob"))

# 8. Reading and Writing Files
with open("example.txt", "w") as file:
    file.write("Hello, World!\n")
    file.write(f"This is a simple file verified for Roll Seed {ROLL_SEED}.")

with open("example.txt", "r") as file:
    content = file.read()
    print("8. File content:\n" + content)

# 9. Basic Exception Handling (try, except, finally)
try:
    result = 10 / 0
except ZeroDivisionError:
    print("9. Error: Division by zero is not allowed.")
finally:
    print("   Finally block: This will always execute.")
```

### Result and Discussion
Executed core Python programming constructs including arithmetic operations, data types, list manipulations, loops, conditional branching, user-defined functions, file I/O, and exception handling.

---
https://colab.research.google.com/drive/1YvDXDLuFBWa75Np12qbv8qBGlZAILOBg?usp=sharing
