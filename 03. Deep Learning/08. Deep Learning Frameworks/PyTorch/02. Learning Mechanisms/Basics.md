
# PyTorch Autograd — Differential Calculus, Gradients and `requires_grad`

## 1. First, understand what we are trying to calculate

In Machine Learning, we have:

- **X** = Input data supplied to the model.
- **Y** = Actual correct answer (target).
- **W** = Weight that the model needs to learn.
- **Prediction** = Answer calculated by the model.
- **Loss** = Measures how far the prediction is from the actual answer.
- **Gradient** = Tells us how the loss changes when a weight changes.

Our goal is to find a suitable W that reduces the loss.

---

## 2. Understand our dataset

Imagine we have three training rows:

| Row | Input X | Actual target Y |
|---|---:|---:|
| 1 | 2 | 10 |
| 2 | 3 | 15 |
| 3 | 4 | 20 |

**Important:**

- X changes for each row because each row has different input data.
- Y changes for each row because each row has a different correct answer.
- W is shared across all three rows in this simple model.

Our model:

    Prediction = X * W

Let's temporarily assume:

    W = 3

| Row | X | W | Prediction |
|---|---:|---:|---:|
| 1 | 2 | 3 | 6 |
| 2 | 3 | 3 | 9 |
| 3 | 4 | 3 | 12 |

**Why do we use the same W?**

Because W is a shared model parameter. The model learns one weight that is used to calculate predictions for all rows.

---

## 3. Calculate the loss

For this example, we use Mean Squared Error (MSE).

The loss for one row:

    Loss = (Prediction - Y)²

Replace Prediction with X * W:

    Loss = (X * W - Y)²

Calculate the loss for each row:

| Row | Calculation | Loss |
|---|---|---:|
| 1 | (6 - 10)² | 16 |
| 2 | (9 - 15)² | 36 |
| 3 | (12 - 20)² | 64 |

MSE takes the average of all three losses:

    MSE = (16 + 36 + 64) / 3

    MSE = 38.67

**Important:** This is the average loss across our three training rows.

---

## 4. Now comes differential calculus

Our goal is to understand:

    How does changing W affect the loss?

In mathematical notation:

    dLoss / dW

This is called the derivative of the loss with respect to W.

We differentiate with respect to W because W is the parameter we want the model to learn.

We normally keep X and the actual target Y fixed during this calculation.

---

## 5. Differentiate the loss equation

Our original equation:

    Loss = (X * W - Y)²

We need to differentiate it with respect to W.

We use the chain rule.

### Step 1: Differentiate the outside

The outside has power 2.

Power rule:

- Bring the power down.
- Subtract 1 from the power.

Therefore:

    2 * (X * W - Y)¹

Remove the power of 1:

    2 * (X * W - Y)

### Step 2: Differentiate the inside

Now differentiate:

    X * W - Y

We are differentiating with respect to W.

Remember:

- X is fixed data.
- W is the variable.
- Y is the fixed target.

Therefore:

| Expression | Derivative with respect to W |
|---|---:|
| X * W | X |
| -Y | 0 |

So the derivative of the inside is:

    X

### Step 3: Apply the chain rule

Multiply the outside derivative by the inside derivative:

    dLoss / dW = 2 * (X * W - Y) * X

**Final derivative:**

    dLoss / dW = 2 * (X * W - Y) * X

**Important: Why do we multiply by X?**

Because the derivative of the inside (X * W - Y), with respect to W, is X.

We do not ignore the inside. We differentiate it too.

---

## 6. Calculate the gradient for each row

We already have:

    W = 3

Our derivative:

    dLoss / dW = 2 * (X * W - Y) * X

### Row 1

    X = 2
    Y = 10
    W = 3

    = 2 * (2 * 3 - 10) * 2
    = 2 * (6 - 10) * 2
    = -16

### Row 2

    X = 3
    Y = 15
    W = 3

    = 2 * (3 * 3 - 15) * 3
    = 2 * (9 - 15) * 3
    = -36

### Row 3

    X = 4
    Y = 20
    W = 3

    = 2 * (4 * 3 - 20) * 4
    = 2 * (12 - 20) * 4
    = -64

---

## 7. Calculate the average gradient

Because we are using the average loss (MSE), we also take the average of the individual gradients.

    Average gradient = (-16 - 36 - 64) / 3

    Average gradient = -38.67

This is the gradient of the average loss with respect to W.

**What does this tell us?**

The gradient is negative.

At the current weight, increasing W will reduce the loss.

---

## 8. Update the weight using the gradient

The optimizer uses the gradient to update W.

For this example, suppose the learning rate is 0.01.

The update formula:

    New W = Old W - (Learning rate * Gradient)

Substitute:

    New W = 3 - (0.01 * -38.67)

    New W = 3.3867

Our weight changes:

    Old W = 3

    New W = 3.3867

The weight increased because the gradient was negative.

**Important:** The optimizer updates the weight. The gradient itself does not update the weight.

---

## 9. Does the gradient depend on the input X?

YES.

Our derivative is:

    dLoss / dW = 2 * (X * W - Y) * X

Notice that X appears in the equation.

Therefore, changing X can change the gradient.

In our example:

| Row | X | Actual Y | Gradient |
|---|---:|---:|---:|
| 1 | 2 | 10 | -16 |
| 2 | 3 | 15 | -36 |
| 3 | 4 | 20 | -64 |

**Important:** The gradient also depends on the current W and the actual target Y.

---

## 10. Does the gradient depend on the loss function?

YES.

Different loss functions have different mathematical equations.

Therefore, their derivatives are also different.

Some common loss functions:

### Mean Squared Error (MSE)

    Loss = (Prediction - Y)²

Used commonly for regression.

### Mean Absolute Error (MAE)

    Loss = |Prediction - Y|

Also used for regression.

### Binary Cross-Entropy (BCE)

Used commonly for binary classification.

**Important:**

Changing the loss function changes the mathematical expression we differentiate.

Even when the dataset, model and weights remain the same, the gradient calculation can change.

---

# PART 2 — PyTorch Autograd

## 11. What is Autograd?

Autograd is PyTorch's automatic differentiation system.

We already differentiated our loss equation manually.

Autograd performs the differentiation automatically.

We do not need to manually write the derivative for every operation.

---

## 12. What does `requires_grad=True` actually do?

Example:

    w = torch.tensor(3.0, requires_grad=True)

This tells PyTorch:

"Track mathematical operations involving this weight so that you can calculate its gradient later."

**Important:**

`requires_grad=True` does NOT calculate the gradient immediately.

It enables gradient tracking.

PyTorch records the operations involving tracked tensors so that it can calculate derivatives later.

---

## 13. What happens if we don't use `requires_grad=True`?

Without gradient tracking:

    w = torch.tensor(3.0)

PyTorch can calculate predictions and loss.

However, it will not track the operations needed to calculate the gradient for W.

In this example, calling `loss.backward()` will fail because the loss has no gradient-tracked computation graph.

Therefore, for ordinary model training, we enable gradient tracking for the model's learnable parameters.

---

## 14. Complete PyTorch example

```python
import torch

# Step 1: Create input data
x = torch.tensor(2.0)

# Step 2: Create actual target
y_true = torch.tensor(10.0)

# Step 3: Create weight
# requires_grad=True enables gradient tracking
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

```text
tensor(-16.)
```

---

## 15. Understand these four important lines

### A. requires_grad=True

```python
w = torch.tensor(3.0, requires_grad=True)
```

Purpose:

Tells PyTorch to track operations involving W for gradient calculation.

### B. Calculate the loss

```python
loss = (prediction - y_true) ** 2
```

Purpose:

Defines the mathematical loss equation.

### C. loss.backward()

```python
loss.backward()
```

Purpose:

Performs automatic differentiation using Autograd.

It calculates the gradients of the loss with respect to the tracked leaf tensors.

### D. w.grad

```python
print(w.grad)
```

Purpose:

Displays the gradient calculated for W.

---

## 16. Most important distinction

| PyTorch | Actual purpose |
|---|---|
| `requires_grad=True` | Enables gradient tracking |
| `loss.backward()` | Calculates gradients |
| `w.grad` | Stores the calculated gradient |
| `optimizer.step()` | Updates the weight using its gradient |
| `optimizer.zero_grad()` | Clears previously accumulated gradients |

**Remember:**

- Autograd calculates gradients.
- The optimizer updates weights.
- These are two different jobs.

---

## 17. Can we calculate gradients for X too?

YES.

For example:

```python
x = torch.tensor(2.0, requires_grad=True)
```

Now PyTorch can also calculate the derivative of the loss with respect to X.

Mathematically:

    dLoss / dX

Similarly, for W:

    dLoss / dW

**Why don't we normally enable it for X?**

Because in ordinary neural-network training, we want to learn the model's parameters (weights and biases), not change the supplied training data.

However, there are special situations where calculating gradients with respect to inputs is useful.

---

# FINAL SUMMARY

| Concept | Meaning |
|---|---|
| X | Input data |
| Y | Actual target |
| W | Learnable model parameter |
| Prediction | Model's calculated answer |
| Loss | Measures prediction error |
| Differential calculus | Calculates how one value changes with respect to another |
| Gradient | Derivative of loss with respect to a parameter |
| Autograd | PyTorch's automatic differentiation system |
| `requires_grad=True` | Enables gradient tracking |
| `loss.backward()` | Calculates gradients |
| `w.grad` | Gives us the calculated gradient |
| Optimizer | Uses gradients to update parameters |

**The complete training sequence:**

    1. Input data (X)
           ↓
    2. Model uses weights (W)
           ↓
    3. Calculate prediction
           ↓
    4. Calculate loss
           ↓
    5. loss.backward()
           ↓
    6. Calculate gradients
           ↓
    7. optimizer.step()
           ↓
    8. Update weights (W)
           ↓
    9. Repeat training

**The central idea:**

The model learns by adjusting its weights. Differential calculus tells us how the loss changes when those weights change. PyTorch Autograd calculates those gradients automatically.
