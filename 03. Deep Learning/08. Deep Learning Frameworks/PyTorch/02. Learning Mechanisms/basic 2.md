
# PyTorch – Computational Graphs

## Lesson 2: How does PyTorch travel backward?

In the previous lesson, we created a computational graph using this example:

```python
import torch

x = torch.tensor(2.0)
y_true = torch.tensor(10.0)

w = torch.tensor(3.0, requires_grad=True)

prediction = x * w

loss = (prediction - y_true) ** 2
```

Before understanding backward propagation, let's understand every calculation in this example.

---

## 1. Understand our starting values

We have three values:

| Variable | Value | Meaning |
|---|---:|---|
| x | 2 | Input |
| w | 3 | Weight |
| y_true | 10 | Actual answer |

### What is a weight?

A weight is a value that the model can learn and change during training.

For now:

```python
w = torch.tensor(3.0, requires_grad=True)
```

This means:

- Our starting weight is 3.
- `requires_grad=True` tells PyTorch to track calculations involving this weight for gradient calculation.

Our goal is to learn a better weight that reduces the loss.

---

## 2. Forward pass – Calculate the prediction

First, we calculate:

```python
prediction = x * w
```

We know:

- x = 2
- w = 3

Now multiply them:

\[
prediction = 2 \times 3
\]

\[
prediction = 6
\]

Our model predicted 6.

But the actual answer is 10.

So our prediction is not correct.

### Visual representation

```text
       x = 2          w = 3
           \          /
            \        /
             Multiply
                 |
                 |
           2 × 3 = 6
                 |
                 v
          prediction = 6
```

---

## 3. Calculate the loss

Now we compare the prediction with the actual answer.

Our formula is:

\[
Loss=(prediction-y_{true})^2
\]

We know:

- Prediction = 6
- Actual answer = 10

Put these values into the formula:

\[
Loss=(6-10)^2
\]

First, perform subtraction:

\[
6-10=-4
\]

Now:

\[
Loss=(-4)^2
\]

Squaring means multiplying the number by itself:

\[
(-4)\times(-4)=16
\]

Therefore:

\[
\boxed{Loss=16}
\]

Our model's loss is 16.

### What does this mean?

The model predicted 6, but the actual answer was 10.

The difference was -4.

After squaring that difference, our loss became 16.

The training goal is to reduce this loss by improving the model's weight.

---

## 4. Our complete forward pass

Let's connect all the calculations.

```text
        x = 2             w = 3
            \             /
             \           /
               Multiply
                  |
                  v
             2 × 3 = 6
                  |
                  v
           Prediction = 6
                  |
                  |
           Actual answer = 10
                  |
                  v
             Subtraction
                6 - 10
                  |
                  v
                 -4
                  |
                  v
                Square
                 (-4)²
                  |
                  v
               Loss = 16
```

This entire process is called the **forward pass**.

Important:

The forward pass calculates the prediction and then calculates the loss.

We have not updated the weight yet.

---

## 5. Now what happens when we call loss.backward()?

Our code:

```python
loss.backward()
```

This tells PyTorch to calculate gradients by travelling backward through the computational graph.

But why backward?

Because we want to know:

**How much does the loss change when we change the weight?**

In mathematical notation:

\[
\frac{dLoss}{dw}
\]

Let's understand that notation.

- `Loss` is the value we want to reduce.
- `w` is the weight we can change.
- `dLoss/dw` tells us how the loss changes when the weight changes.

This is called the gradient of the loss with respect to the weight.

---

## 6. Understand backward propagation visually

Remember our forward calculation:

```text
       x = 2          w = 3
           \          /
            Multiply
                |
                v
          Prediction = 6
                |
                v
          Subtraction
             6 - 10
                |
                v
               -4
                |
                v
              Square
                |
                v
             Loss = 16
```

During backward propagation, PyTorch travels in the opposite direction:

```text
              Loss = 16
                  |
                  v
                Square
                  |
                  v
             Subtraction
                  |
                  v
              Multiply
                  |
                  v
               Weight
                 (w)
```

It starts from the loss and travels backward through the operations.

**Important:** PyTorch is not changing the weight while travelling backward. It is calculating gradients.

The optimizer changes the weight later.

---

## 7. How does PyTorch calculate the gradient?

This is the most important part.

We want:

\[
\frac{dLoss}{dw}
\]

Our original loss formula is:

\[
Loss=(xw-y)^2
\]

We will calculate this step by step using the chain rule.

### Step 1: Identify the operations

Our formula:

\[
Loss=(xw-y)^2
\]

Contains three operations:

1. Multiply x and w.
2. Subtract y.
3. Square the result.

Let's separate them.

First operation:

\[
a=xw
\]

Second operation:

\[
b=a-y
\]

Third operation:

\[
Loss=b^2
\]

Now our calculation looks like this:

```text
x and w
   |
   v
Multiply
   |
   v
a = xw
   |
   v
Subtract y
   |
   v
b = a - y
   |
   v
Square
   |
   v
Loss = b²
```

Why did we separate the operations?

Because the chain rule calculates the gradient through each operation.

### Step 2: Calculate the gradient of the square operation

Our final operation is:

\[
Loss=b^2
\]

We differentiate with respect to b.

Using the power rule:

\[
\frac{dLoss}{db}=2b
\]

Remember our value:

\[
b=-4
\]

Substitute -4:

\[
\frac{dLoss}{db}=2\times(-4)
\]

\[
\boxed{\frac{dLoss}{db}=-8}
\]

What does -8 mean?

It tells us how the loss changes when the value b changes at this point.

### Step 3: Calculate the gradient of the subtraction operation

Our second operation is:

\[
b=a-y
\]

We want to know how b changes when a changes.

Differentiate with respect to a:

\[
\frac{db}{da}=1
\]

Why is the answer 1?

Because:

\[
b=a-y
\]

If a increases by 1 while y stays fixed, b also increases by 1.

Therefore:

\[
\boxed{\frac{db}{da}=1}
\]

### Step 4: Calculate the gradient of the multiplication operation

Our first operation is:

\[
a=xw
\]

We want to calculate the gradient with respect to w.

Remember:

- x = 2
- w = 3
- x is treated as a fixed input.
- w is the variable we want to differentiate.

Differentiate:

\[
\frac{da}{dw}=x
\]

Substitute x = 2:

\[
\boxed{\frac{da}{dw}=2}
\]

Why is the answer 2?

Because:

\[
a=2w
\]

If w increases by 1, a increases by 2.

For example:

| w | a = 2 × w |
|---:|---:|
| 3 | 6 |
| 4 | 8 |
| 5 | 10 |
| 6 | 12 |

Every time w increases by 1, a increases by 2.

That is why the derivative is 2.

---

## 8. Apply the chain rule

Now we have calculated all three gradients.

| Operation | Gradient |
|---|---:|
| Square | -8 |
| Subtraction | 1 |
| Multiplication | 2 |

The chain rule tells us to multiply these gradients together.

\[
\frac{dLoss}{dw}
=
\frac{dLoss}{db}
\times
\frac{db}{da}
\times
\frac{da}{dw}
\]

Substitute the values:

\[
=(-8)\times 1\times 2
\]

First:

\[
-8\times1=-8
\]

Then:

\[
-8\times2=-16
\]

Therefore:

\[
\boxed{\frac{dLoss}{dw}=-16}
\]

This is our final gradient.

### What did we just calculate?

We calculated how the loss changes when the weight changes.

Our gradient is:

\[
\boxed{-16}
\]

The negative sign tells us that, at this particular point, increasing the weight will reduce the loss locally.

---

## 9. How does PyTorch do this automatically?

We just calculated the gradient manually.

But PyTorch can perform these calculations automatically.

Our code:

```python
import torch

x = torch.tensor(2.0)
y_true = torch.tensor(10.0)

w = torch.tensor(3.0, requires_grad=True)

# Forward pass
prediction = x * w

# Calculate loss
loss = (prediction - y_true) ** 2

# Backward pass
loss.backward()

# Read the gradient
print(w.grad)
```

Output:

```text
tensor(-16.)
```

Compare:

| Method | Gradient |
|---|---:|
| Our manual calculation | -16 |
| PyTorch Autograd | -16 |

Both give the same answer.

PyTorch automatically applies the chain rule through the recorded computational graph.

This automatic differentiation system is called **Autograd**.

---

## 10. Important distinction: Backward pass does not update weights

This is very important.

Consider these three steps:

### Step 1: Calculate prediction and loss

```python
prediction = x * w
loss = (prediction - y_true) ** 2
```

The model calculates its prediction and loss.

### Step 2: Calculate gradients

```python
loss.backward()
```

PyTorch calculates the gradient.

Our result:

```text
w.grad = -16
```

The weight is still 3.

### Step 3: Update the weight

```python
optimizer.step()
```

The optimizer uses the gradient to update the weight.

For example, if the learning rate is 0.01:

\[
NewWeight=OldWeight-(LearningRate\times Gradient)
\]

Substitute:

\[
NewWeight=3-(0.01\times-16)
\]

First:

\[
0.01\times-16=-0.16
\]

Then:

\[
NewWeight=3-(-0.16)
\]

\[
\boxed{NewWeight=3.16}
\]

Our weight changed from 3 to 3.16.

Why did it increase?

Because the gradient was negative. Subtracting a negative value increases the weight.

The optimizer is trying to move the weight in a direction that reduces the loss.

**Remember:**

- `loss.backward()` calculates gradients.
- `optimizer.step()` updates weights.

They perform different jobs.

---

## 11. Complete training example in PyTorch

Here is how the pieces fit together:

```python
import torch

# Input and actual answer
x = torch.tensor(2.0)
y_true = torch.tensor(10.0)

# Initial weight
w = torch.tensor(3.0, requires_grad=True)

# Optimizer
optimizer = torch.optim.SGD([w], lr=0.01)

# Step 1: Forward pass
prediction = x * w

# Step 2: Calculate loss
loss = (prediction - y_true) ** 2

# Step 3: Clear old gradients
optimizer.zero_grad()

# Step 4: Backward pass
loss.backward()

# Step 5: Update weight
optimizer.step()

print("Prediction:", prediction.item())
print("Loss:", loss.item())
print("Gradient:", w.grad.item())
print("Updated weight:", w.item())
```

Expected output:

```text
Prediction: 6.0
Loss: 16.0
Gradient: -16.0
Updated weight: 3.16
```

Notice the order:

```text
Forward pass
     |
     v
Calculate loss
     |
     v
Clear old gradients
     |
     v
loss.backward()
     |
     v
Calculate gradients
     |
     v
optimizer.step()
     |
     v
Update weights
```

---

## 12. Why do we need zero_grad()?

PyTorch accumulates gradients by default.

That means if we calculate gradients multiple times without clearing them, the new gradients are added to the old gradients.

For example:

First backward pass:

```text
Gradient = -16
```

If we perform another backward pass without clearing the gradient, the previous gradient can accumulate with the new one.

That is why training loops normally use:

```python
optimizer.zero_grad()
```

before calculating the next batch's gradients.

---

## 13. Complete difference between forward and backward propagation

| Forward pass | Backward pass |
|---|---|
| Starts with inputs | Starts with loss |
| Performs calculations | Travels backward through operations |
| Produces prediction | Calculates gradients |
| Calculates loss | Finds how loss changes with weights |
| Does not update weights by itself | Does not update weights by itself |

The optimizer performs the weight update separately.

---

## 14. Final summary

Remember our example:

```python
x = 2
w = 3
y_true = 10
```

Forward calculations:

\[
Prediction=2\times3=6
\]

\[
Loss=(6-10)^2=16
\]

Backward calculations:

\[
\frac{dLoss}{dw}
=
(-8)\times1\times2
\]

\[
Gradient=-16
\]

Weight update with learning rate 0.01:

\[
NewWeight=3-(0.01\times-16)
\]

\[
NewWeight=3.16
\]

The complete process:

```text
INPUT
  |
  v
FORWARD PASS
  |
  v
PREDICTION
  |
  v
LOSS
  |
  v
BACKWARD PASS
  |
  v
GRADIENT
  |
  v
OPTIMIZER
  |
  v
UPDATED WEIGHT
```

# Check Your Understanding

### Question 1

We have:

```python
x = 2
w = 3
prediction = x * w
```

What is the prediction?

A. 5

B. 6

C. 10

### Question 2

Our prediction is 6 and our actual answer is 10.

Our loss formula is:

\[
Loss=(Prediction-Actual)^2
\]

What is the loss?

A. 4

B. -4

C. 16

### Question 3

What does `loss.backward()` do?

A. Directly updates the weight.

B. Calculates gradients by travelling backward through the computational graph.

C. Calculates a new prediction.

### Question 4

Our gradient is -16.

What does the negative gradient tell us at the current weight?

A. Increasing the weight will locally reduce the loss.

B. Increasing the weight will always increase the loss.

C. The loss is negative.

### Question 5

Which PyTorch command updates the weight using the calculated gradient?

A. `loss.backward()`

B. `optimizer.step()`

C. `requires_grad=True`

---

**Next lesson:** We will learn `grad_fn` — how to see which operation created a tensor and how PyTorch represents operations inside its computational graph.
