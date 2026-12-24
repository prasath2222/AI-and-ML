
# PYTORCH AUTOGRAD — COMPLETE DIFFERENTIAL CALCULUS AND GRADIENT FOUNDATION

# PART 1 — UNDERSTANDING GRADIENTS

## 1. What is a gradient?

A gradient tells us how quickly one value changes when another value changes.

For example:

    y = x²

Suppose:

    x = 3

Then:

    y = 3²
    y = 9

Now imagine we change X.

The question is:

**How much does Y change when X changes?**

This is what we want to calculate using a gradient.

---

## 2. Approximate gradient (using previous and new values)

Before learning exact differentiation, let's understand how we calculate an approximate gradient.

We use two nearby values:

- Previous value.
- New value.

Consider:

    y = x²

Suppose:

    Previous X = 3
    New X = 3.1

### Step 1 — Calculate the previous Y

    Previous Y = 3²

    Previous Y = 9

### Step 2 — Calculate the new Y

    New Y = 3.1²

    New Y = 9.61

Now we have:

| Value | X | Y |
|---|---:|---:|
| Previous | 3 | 9 |
| New | 3.1 | 9.61 |

### Step 3 — Calculate the change in X

Subtract the previous X from the new X.

    Change in X = New X - Previous X

    Change in X = 3.1 - 3

    Change in X = 0.1

### Step 4 — Calculate the change in Y

Subtract the previous Y from the new Y.

    Change in Y = New Y - Previous Y

    Change in Y = 9.61 - 9

    Change in Y = 0.61

### Step 5 — Calculate the approximate gradient

Now divide the change in Y by the change in X.

    Approximate Gradient = Change in Y / Change in X

Mathematically:

    Gradient ≈ (New Y - Previous Y)
               --------------------------------
               (New X - Previous X)

Substitute our values:

    = (9.61 - 9) / (3.1 - 3)

    = 0.61 / 0.1

    = 6.1

**Approximate gradient = 6.1**

### Important: Why do we divide?

Because we want to know:

    How much does Y change
    for each unit of change in X?

For example:

    Y changed by 0.61.

    X changed by 0.1.

    0.61 / 0.1 = 6.1

The approximate gradient is 6.1.

### Step 6 — What happens if we use a smaller change?

We don't have to choose 0.1.

We can choose 0.01 or 0.001.

Let's try.

Previous X:

    X = 3

New X:

    X = 3.01

Calculate Y:

    Previous Y = 3²
               = 9

    New Y = 3.01²
          = 9.0601

Calculate the change in Y:

    Change in Y = 9.0601 - 9

    Change in Y = 0.0601

Calculate the change in X:

    Change in X = 3.01 - 3

    Change in X = 0.01

Calculate the gradient:

    Gradient = 0.0601 / 0.01

    Gradient = 6.01

**Approximate gradient = 6.01**

### Step 7 — Compare different changes

| Previous X | New X | Change in X | Approximate gradient |
|---:|---:|---:|---:|
| 3 | 3.1 | 0.1 | 6.1 |
| 3 | 3.01 | 0.01 | 6.01 |
| 3 | 3.001 | 0.001 | 6.001 |

Notice:

As the change in X becomes smaller, our approximate gradient gets closer to 6.

This is important because the exact gradient at X = 3 is 6.

**Important distinction:**

- Approximate gradient uses two nearby points.
- Exact differentiation calculates the gradient at the exact point.

---

## 3. Exact gradient (differential calculus)

Now let's understand the second method.

Instead of comparing two nearby values manually, differential calculus finds the rate of change at an exact point.

For:

    y = x²

The derivative is:

    dy/dx = 2x

At:

    x = 3

Substitute:

    dy/dx = 2 * 3

    dy/dx = 6

**Exact gradient = 6**

### Compare both methods

| Method | Calculation | Result |
|---|---|---:|
| Approximate, change 0.1 | 0.61 / 0.1 | 6.1 |
| Approximate, change 0.01 | 0.0601 / 0.01 | 6.01 |
| Approximate, change 0.001 | 0.006001 / 0.001 | 6.001 |
| Exact differentiation | 2 × 3 | 6 |

### What is the mathematical difference?

The approximate method is called the finite difference method.

Its general formula is:

    Gradient ≈ (f(x + h) - f(x)) / h

Here:

- f(x) = Previous output.
- f(x + h) = New output.
- h = Change in X.

The exact derivative is defined using a limit:

    f'(x) = lim(h → 0) [f(x + h) - f(x)] / h

What does this mean?

It means we make the change in X approach zero and find the limiting gradient.

We do not actually divide by zero.

**Important:**

PyTorch Autograd uses automatic differentiation, not repeated finite-difference calculations.

---

# PART 2 — UNDERSTANDING DIFFERENTIAL NOTATION

## 4. What does dy/dx actually mean?

Consider:

    y = x²

The derivative is written as:

    dy/dx

Read this as:

    Change in Y with respect to X.

It tells us how quickly Y changes when X changes.

Understand the symbols:

| Symbol | Meaning |
|---|---|
| y | Original output |
| x | Original input |
| dy | Infinitesimal change in output |
| dx | Infinitesimal change in input |
| dy/dx | Derivative of Y with respect to X |

### Example

    y = x²

Differentiate:

    dy/dx = 2x

At X = 3:

    dy/dx = 2 * 3

    dy/dx = 6

The gradient at X = 3 is 6.

At X = 4:

    dy/dx = 2 * 4

    dy/dx = 8

The gradient at X = 4 is 8.

### Important: The gradient changes depending on X.

| X | Derivative 2X | Gradient |
|---:|---:|---:|
| 2 | 2 × 2 | 4 |
| 3 | 2 × 3 | 6 |
| 4 | 2 × 4 | 8 |
| 5 | 2 × 5 | 10 |
| 6 | 2 × 6 | 12 |

The derivative formula remains 2X, but the gradient value changes when X changes.

### Check your understanding

If:

    y = x²

And:

    x = 4

What is the gradient?

A. 4

B. 6

C. 8

D. 16

Correct answer: C. 8

Explanation:

    dy/dx = 2x

    = 2 * 4

    = 8

---

# PART 3 — DIFFERENTIATION RULES

## 5. Power rule

The power rule is one of the most important differentiation rules.

It is used when a variable has a power.

For example:

    y = x²

### Remember these two steps:

1. Bring the power down in front.
2. Subtract 1 from the original power.

Mathematical formula:

    d(xⁿ)/dx = n * xⁿ⁻¹

In simple words:

    Bring the power down.
    Reduce the power by 1.

### Example 1

Original:

    y = x²

Bring 2 down:

    2x²

Subtract 1 from the power:

    2x¹

Final derivative:

    2x

### Example 2

Original:

    y = x³

Bring 3 down:

    3x³

Subtract 1:

    3x²

Final derivative:

    3x²

### Example 3

Original:

    y = x⁴

Bring 4 down:

    4x⁴

Subtract 1:

    4x³

Final derivative:

    4x³

### Example 4

Original:

    y = x⁵

Bring 5 down:

    5x⁵

Subtract 1:

    5x⁴

Final derivative:

    5x⁴

### Remember this pattern

| Original | Derivative |
|---|---|
| x² | 2x |
| x³ | 3x² |
| x⁴ | 4x³ |
| x⁵ | 5x⁴ |
| x⁶ | 6x⁵ |
| x⁷ | 7x⁶ |

### Your turn

Differentiate:

    y = x⁷

A. 7x⁶

B. 6x⁷

C. 7x⁷

D. x⁶

Correct answer: A. 7x⁶

Explanation:

    Bring 7 down.

    7x⁷

    Subtract 1 from the power.

    7x⁶

---

## 6. Differentiating a constant multiplied by X

Consider:

    y = 5x

Remember:

    x = x¹

Using the power rule:

    5 * 1 * x¹⁻¹

Simplify:

    5x⁰

Anything raised to the power zero is 1.

Therefore:

    5 * 1 = 5

Final derivative:

    dy/dx = 5

**The derivative of 5x is 5.**

### More examples

| Original | Derivative |
|---|---:|
| 2x | 2 |
| 5x | 5 |
| 7x | 7 |
| 10x | 10 |
| 12x | 12 |
| 15x | 15 |
| 100x | 100 |

### Your turn

Differentiate:

    y = 12x

A. 12

B. 12x

C. 1

D. 0

Correct answer: A. 12

Explanation:

    12x = 12x¹

    = 12 * 1 * x⁰

    = 12

---

## 7. Differentiating a constant

Consider:

    y = 10

There is no X in this equation.

The value always remains 10.

It does not change when X changes.

Therefore:

    dy/dx = 0

**The derivative of a constant is always zero.**

### More examples

| Original | Derivative |
|---|---:|
| 5 | 0 |
| 10 | 0 |
| 20 | 0 |
| 100 | 0 |
| 500 | 0 |

---

## 8. Differentiating expressions with multiple terms

Consider:

    y = 3x² + 5x + 7

We have three terms:

    3x²
    5x
    7

We differentiate each term separately.

### Step 1 — First term

    3x²

Bring 2 down and reduce the power:

    3 * 2x¹

    = 6x

### Step 2 — Second term

    5x

The derivative of 5x is:

    5

### Step 3 — Third term

    7

The derivative of a constant is:

    0

### Step 4 — Combine everything

Original:

    y = 3x² + 5x + 7

After differentiation:

    dy/dx = 6x + 5 + 0

Final derivative:

    dy/dx = 6x + 5

**Important:**

We differentiate each term separately and combine the results.

---

## 9. Complete differentiation practice

Consider:

    y = 3x³ + 4x² + 5x + 10

We have four terms.

We differentiate each term separately.

### Step 1 — First term

Original:

    3x³

Bring 3 down and reduce the power:

    3 * 3x²

    = 9x²

### Step 2 — Second term

Original:

    4x²

    4 * 2x

    = 8x

### Step 3 — Third term

Original:

    5x

    = 5

### Step 4 — Fourth term

Original:

    10

    = 0

### Step 5 — Combine everything

Original:

    y = 3x³ + 4x² + 5x + 10

After differentiation:

    dy/dx = 9x² + 8x + 5 + 0

Final derivative:

    dy/dx = 9x² + 8x + 5

### Now find the gradient at a particular X

Suppose:

    x = 2

Our derivative:

    dy/dx = 9x² + 8x + 5

Substitute X = 2:

    = 9(2²) + 8(2) + 5

    = 9(4) + 16 + 5

    = 36 + 16 + 5

    = 57

The gradient at X = 2 is 57.

### Your turn

Given:

    y = 2x³ + 3x² + 4x + 7

Find its derivative.

A. 6x² + 6x + 4

B. 2x² + 3x + 4

C. 6x³ + 6x² + 4

D. 6x² + 3x + 7

Correct answer: A.

Explanation:

    2x³ → 6x²

    3x² → 6x

    4x → 4

    7 → 0

Combine:

    dy/dx = 6x² + 6x + 4

---

# PART 4 — CONNECT DIFFERENTIAL CALCULUS TO MACHINE LEARNING

## 10. Understand X, Y, W and Prediction

Now let's connect differential calculus to Machine Learning.

Imagine we have three training rows:

| Row | Input X | Actual target Y |
|---|---:|---:|
| 1 | 2 | 10 |
| 2 | 3 | 15 |
| 3 | 4 | 20 |

Our model:

    Prediction = X * W

Understand the variables:

- X = Input data supplied to the model.
- Y = Actual correct answer.
- W = Weight that the model needs to learn.
- Prediction = Answer calculated by the model.

**Important distinction:**

X and Y come from our dataset.

W is a learnable model parameter.

X and Y can have different values for different rows.

The same W is used across these three rows in our simple model.

---

## 11. Why do we keep W as a variable?

Because W is what we want the model to learn.

Let's temporarily assume:

    W = 3

Calculate the predictions:

| Row | X | W | Prediction |
|---|---:|---:|---:|
| 1 | 2 | 3 | 6 |
| 2 | 3 | 3 | 9 |
| 3 | 4 | 3 | 12 |

Notice:

- X changes for each row.
- W remains the same.
- Prediction changes because X changes.

The model needs to find a suitable W that makes its predictions closer to the actual targets.

---

## 12. What is a loss function?

A loss function measures how far the model's prediction is from the actual answer.

For example:

    Prediction = 6

    Actual Y = 10

The prediction is wrong by 4.

A loss function converts this error into a numerical value.

Different loss functions calculate errors differently.

For now, we will use Mean Squared Error (MSE).

---

## 13. Mean Squared Error (MSE)

The loss for one row:

    Loss = (Prediction - Y)²

Replace Prediction with X * W:

    Loss = (X * W - Y)²

Let's calculate the loss for all three rows.

Our predictions:

| Row | Prediction | Actual Y |
|---|---:|---:|
| 1 | 6 | 10 |
| 2 | 9 | 15 |
| 3 | 12 | 20 |

Calculate each loss:

### Row 1

    Loss = (6 - 10)²

    Loss = (-4)²

    Loss = 16

### Row 2

    Loss = (9 - 15)²

    Loss = (-6)²

    Loss = 36

### Row 3

    Loss = (12 - 20)²

    Loss = (-8)²

    Loss = 64

### Calculate average loss

MSE takes the average of the individual squared errors.

    MSE = (16 + 36 + 64) / 3

    MSE = 116 / 3

    MSE = 38.6667

This is the average loss across all three rows.

---

## 14. What do we differentiate in Machine Learning?

Now comes the important part.

We want to know:

    How does changing W affect the loss?

Mathematically:

    dLoss / dW

This is called the derivative of the loss with respect to W.

Why W?

Because W is the model parameter we want to learn.

During ordinary model training:

- X is supplied training data.
- Y is the correct target.
- W is the learnable parameter.

Therefore, we normally calculate the loss gradient with respect to W.

**Important:**

We are NOT differentiating X, Y and W all together.

We are differentiating the loss with respect to the parameter W.

---

## 15. Apply differential calculus to the loss equation

Our loss equation:

    Loss = (X * W - Y)²

We want:

    dLoss / dW

We need the chain rule because the equation contains an expression inside another expression.

### What is the chain rule?

The chain rule tells us how to differentiate a function that contains another function inside it.

Simple process:

    1. Differentiate the outside expression.

    2. Differentiate the inside expression.

    3. Multiply both derivatives.

### Step 1 — Differentiate the outside

Our equation:

    Loss = (X * W - Y)²

The outside power is 2.

Using the power rule:

    2 * (X * W - Y)¹

Remove the power of 1:

    2 * (X * W - Y)

### Step 2 — Differentiate the inside

Now differentiate:

    X * W - Y

We are differentiating with respect to W.

Remember:

- X is fixed.
- W is the variable.
- Y is fixed.

Differentiate each part:

| Expression | Derivative with respect to W |
|---|---:|
| X * W | X |
| -Y | 0 |

Why does X * W become X?

Because X is a constant multiplier and W is the variable.

Using the power rule:

    X * W¹

    X * 1 * W⁰

    = X * 1

    = X

Why does -Y become zero?

Because Y is a fixed target value.

The derivative of a constant is zero.

Therefore:

    Derivative of (X * W - Y) = X

### Step 3 — Apply the chain rule

We already calculated:

    Outside derivative = 2 * (X * W - Y)

    Inside derivative = X

Multiply them:

    dLoss / dW = 2 * (X * W - Y) * X

Final derivative:

    dLoss / dW = 2 * (X * W - Y) * X

**Important:**

We did NOT ignore the inside of the bracket.

We differentiated the inside too.

That is why X appears at the end.

---

## 16. Calculate the gradient for each row

Our formula:

    dLoss / dW = 2 * (X * W - Y) * X

We already know:

    W = 3

### Row 1

    X = 2
    Y = 10
    W = 3

Substitute:

    = 2 * (2 * 3 - 10) * 2

    = 2 * (6 - 10) * 2

    = 2 * (-4) * 2

    = -16

### Row 2

    X = 3
    Y = 15
    W = 3

Substitute:

    = 2 * (3 * 3 - 15) * 3

    = 2 * (9 - 15) * 3

    = 2 * (-6) * 3

    = -36

### Row 3

    X = 4
    Y = 20
    W = 3

Substitute:

    = 2 * (4 * 3 - 20) * 4

    = 2 * (12 - 20) * 4

    = 2 * (-8) * 4

    = -64

### Gradient comparison

| Row | X | Y | W | Gradient |
|---|---:|---:|---:|---:|
| 1 | 2 | 10 | 3 | -16 |
| 2 | 3 | 15 | 3 | -36 |
| 3 | 4 | 20 | 3 | -64 |

---

## 17. Calculate the average gradient

We used MSE, which calculates the average loss.

Therefore, the gradient of the average loss is also the average of the individual gradients.

    Average gradient = (-16 - 36 - 64) / 3

    Average gradient = -116 / 3

    Average gradient = -38.6667

This is the gradient of the average loss with respect to W.

**Important:**

The gradient depends on:

1. Input X.
2. Actual target Y.
3. Current weight W.
4. The loss function being used.

---

## 18. What does a negative gradient mean?

Our gradient:

    Gradient = -38.6667

A negative gradient tells us that, at the current weight, increasing W will reduce the loss locally.

The optimizer uses this gradient to update W.

The update formula:

    New W = Old W - (Learning rate * Gradient)

Suppose:

    Old W = 3

    Learning rate = 0.01

    Gradient = -38.6667

Substitute:

    New W = 3 - (0.01 * -38.6667)

    New W = 3 + 0.386667

    New W = 3.386667

Our weight changes:

    Old W = 3

    New W = 3.386667

The weight increased because the gradient was negative.

**Important:**

The gradient tells us how the loss changes.

The optimizer uses the gradient to update the weight.

These are two different operations.

---

## 19. Does the gradient depend on the input X?

YES.

Our derivative:

    dLoss / dW = 2 * (X * W - Y) * X

Notice that X appears in the equation.

Changing X can change the gradient.

Our example:

| Row | X | Y | Gradient |
|---|---:|---:|---:|
| 1 | 2 | 10 | -16 |
| 2 | 3 | 15 | -36 |
| 3 | 4 | 20 | -64 |

The gradient is different for each row.

The combined gradient is the average across the rows.

---

## 20. Does the gradient depend on the loss function?

YES.

Different loss functions have different mathematical equations.

Therefore, their derivatives are also different.

### A. Mean Squared Error (MSE)

    Loss = (Prediction - Y)²

Used commonly for regression.

### B. Mean Absolute Error (MAE)

    Loss = |Prediction - Y|

Also used for regression.

### C. Binary Cross-Entropy (BCE)

Used commonly for binary classification.

It has a different mathematical equation.

**Important:**

Changing the loss function changes the mathematical expression we differentiate.

Even when X, Y and W remain the same, the gradient can change.

---

# PART 5 — PYTORCH AUTOGRAD

## 21. What is Autograd?

Autograd is PyTorch's automatic differentiation system.

We already calculated the derivatives manually using differential calculus.

Autograd performs these calculations automatically.

We do not need to manually write every derivative in our Python code.

---

## 22. What does requires_grad=True actually do?

Consider:

    w = torch.tensor(3.0)

PyTorch knows that W contains the value 3.

But we have not enabled gradient tracking for W.

Now consider:

    w = torch.tensor(3.0, requires_grad=True)

This tells PyTorch:

    Track mathematical operations involving W
    so that you can calculate its gradient later.

**Important:**

requires_grad=True does NOT calculate the gradient immediately.

It enables gradient tracking.

PyTorch records operations involving tracked tensors in a computational graph.

This graph allows PyTorch to calculate derivatives later.

---

## 23. What happens when we use requires_grad=True?

Consider:

```python
import torch

x = torch.tensor(2.0)

w = torch.tensor(3.0, requires_grad=True)

prediction = x * w

loss = (prediction - 10) ** 2
```

PyTorch performs these operations:

    W = 3

    Prediction = X * W

    Prediction = 2 * 3

    Prediction = 6

    Loss = (Prediction - 10)²

    Loss = (6 - 10)²

    Loss = 16

Because W has requires_grad=True, PyTorch tracks the operations needed to calculate the derivative with respect to W.

---

## 24. What happens if we don't use requires_grad=True?

Consider:

```python
w = torch.tensor(3.0)

prediction = x * w

loss = (prediction - 10) ** 2

loss.backward()
```

PyTorch can calculate the prediction and loss.

However, it has not tracked the operations for calculating W's gradient.

In this example, calling backward() will fail because the loss has no gradient-tracked computation graph.

Therefore, we enable gradient tracking for the parameters we want to learn.

---

## 25. Which exact PyTorch command performs differential calculus?

The exact command is:

    loss.backward()

This command tells PyTorch to perform automatic differentiation.

Understand these four lines:

### A. Enable gradient tracking

```python
w = torch.tensor(3.0, requires_grad=True)
```

Purpose:

Tell PyTorch to track operations involving W for gradient calculation.

### B. Define the loss equation

```python
loss = (prediction - y_true) ** 2
```

Purpose:

Calculate the loss using our mathematical equation.

### C. Perform automatic differentiation

```python
loss.backward()
```

Purpose:

Calculate the gradients using Autograd and the chain rule.

### D. Retrieve the gradient

```python
print(w.grad)
```

Purpose:

Display the gradient calculated for W.

---

## 26. Complete PyTorch example

```python
import torch

# Step 1: Create input data
x = torch.tensor(2.0)

# Step 2: Create actual target
y_true = torch.tensor(10.0)

# Step 3: Create weight
# Enable gradient tracking for W
w = torch.tensor(3.0, requires_grad=True)

# Step 4: Calculate prediction
prediction = x * w

# Step 5: Calculate loss
loss = (prediction - y_true) ** 2

# Step 6: Perform automatic differentiation
loss.backward()

# Step 7: Display the gradient
print(w.grad)
```

Output:

    tensor(-16.)

Compare the results:

| Method | Gradient |
|---|---:|
| Manual differential calculus | -16 |
| PyTorch Autograd | -16 |

PyTorch calculated the same derivative automatically.

---

## 27. Understand these important PyTorch commands

| Command | Actual purpose |
|---|---|
| requires_grad=True | Enables gradient tracking |
| loss.backward() | Calculates gradients |
| w.grad | Stores the calculated gradient |
| optimizer.step() | Updates weights using gradients |
| optimizer.zero_grad() | Clears previously accumulated gradients |

**Important distinction:**

Autograd calculates gradients.

The optimizer updates weights.

The optimizer does not calculate the derivatives itself.

---

## 28. Can we calculate gradients for X too?

YES.

We can also enable gradient tracking for X.

Example:

```python
import torch

x = torch.tensor(2.0, requires_grad=True)

w = torch.tensor(3.0, requires_grad=True)

prediction = x * w

loss = (prediction - 10) ** 2

loss.backward()

print(x.grad)
print(w.grad)
```

Now PyTorch calculates:

    dLoss / dX

And:

    dLoss / dW

**Why don't we normally enable it for X?**

Because in ordinary neural-network training:

- X is the supplied training data.
- W is the learnable model parameter.
- We normally want to update W, not change the supplied input data.

However, calculating gradients with respect to X is useful in special situations, such as input optimization and adversarial machine learning.

---

# PART 6 — COMPLETE LEARNING SUMMARY

## 29. Differential calculus summary

| Concept | Meaning |
|---|---|
| Differentiation | Finding the rate of change of a function |
| Gradient | Rate of change at a particular point |
| dy/dx | Derivative of Y with respect to X |
| Power rule | Bring down the power and subtract 1 |
| Constant derivative | Always zero |
| Constant multiplied by X | The constant itself |
| Multiple terms | Differentiate each term separately |
| Chain rule | Differentiate the outside and inside, then multiply |
| Approximate gradient | Uses two nearby values |
| Exact derivative | Calculated using differential calculus |
| Finite difference | Uses the difference between two nearby function values |
| Limit | Makes the input change approach zero |

## 30. Machine Learning summary

| Concept | Meaning |
|---|---|
| X | Input data |
| Y | Actual target |
| W | Learnable weight |
| Prediction | Model's calculated answer |
| Loss | Measures prediction error |
| MSE | Average squared prediction error |
| Gradient | Derivative of loss with respect to a parameter |
| Learning rate | Controls the size of weight updates |
| Optimizer | Updates model parameters using gradients |

## 31. PyTorch summary

| Concept | Meaning |
|---|---|
| PyTorch | Deep Learning framework |
| Autograd | Automatic differentiation system |
| requires_grad=True | Enables gradient tracking |
| Computational graph | Records operations needed for differentiation |
| loss.backward() | Performs automatic differentiation |
| w.grad | Stores the gradient for W |
| optimizer.step() | Updates W |
| optimizer.zero_grad() | Clears accumulated gradients |

---

# PART 7 — COMPLETE TRAINING PROCESS

This is the overall process used when training a neural network.

    1. Prepare input data (X)
                |
                v
    2. Prepare actual targets (Y)
                |
                v
    3. Initialize model parameters (W)
                |
                v
    4. Forward pass
       Calculate predictions
                |
                v
    5. Calculate loss
       Compare predictions with actual targets
                |
                v
    6. Enable gradient tracking
       Model parameters have requires_grad=True
                |
                v
    7. Backward pass
       loss.backward()
                |
                v
    8. Calculate gradients
       Read parameter.grad
                |
                v
    9. Optimizer update
       optimizer.step()
                |
                v
    10. Clear old gradients
        optimizer.zero_grad()
                |
                v
    11. Repeat training

**The central idea:**

The model learns by adjusting its weights.

Differential calculus tells us how the loss changes when those weights change.

PyTorch Autograd calculates those derivatives automatically.

The optimizer uses those gradients to update the weights.

---

# NEXT TOPIC — COMPUTATIONAL GRAPHS

After understanding differential calculus and Autograd, the next topic is:

**How does PyTorch remember the mathematical operations?**

For example:

    W
    |
    v
    Prediction = X * W
    |
    v
    Loss = (Prediction - Y)²
    |
    v
    loss.backward()

We will learn:

1. What a computational graph is.
2. How PyTorch records mathematical operations.
3. What grad_fn means.
4. What leaf tensors are.
5. How backward propagation travels through the graph.
6. How the chain rule is applied automatically.


# PyTorch – Computational Graphs
## Lesson 1: What is a Computational Graph?

### 1. First, remember our previous example

```python
import torch

x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True)

prediction = x * w

print(prediction)
```

Calculation:

- x = 2
- w = 3
- prediction = x × w
- prediction = 2 × 3
- prediction = 6

The answer is 6.

### 2. What does PyTorch do behind the scenes?

When we write:

```python
prediction = x * w
```

PyTorch performs the multiplication.

But because `w` has:

```python
requires_grad=True
```

PyTorch also remembers the operation.

It remembers:

- There was a value called `x`.
- There was a value called `w`.
- We multiplied `x` and `w`.
- The result was stored in `prediction`.

**Why does PyTorch remember this?**

Because later, when we call:

```python
prediction.backward()
```

PyTorch needs to know how the result was calculated so it can calculate gradients.

### 3. What is a Computational Graph?

A computational graph is simply a record of the mathematical operations used to calculate a result.

Imagine our calculation:

```python
prediction = x * w
```

The graph looks like this:

```text
     x = 2       w = 3
         \       /
          \     /
        Multiply (*)
              |
              |
       prediction = 6
```

Understand these three things:

1. `x` and `w` are the input values.
2. `Multiply (*)` is the operation.
3. `prediction` is the result.

This is a very simple computational graph.

### 4. Important point

A computational graph is NOT the same thing as a normal plotted graph.

It is a record of how mathematical calculations are connected.

PyTorch uses this record to calculate gradients automatically during backpropagation.
