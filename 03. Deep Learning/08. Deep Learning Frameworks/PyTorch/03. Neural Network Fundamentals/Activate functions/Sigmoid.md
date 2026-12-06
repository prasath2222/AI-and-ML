# Sigmoid Activation Function — Complete Notes

## 1. What is Sigmoid?

Sigmoid is an **activation function** used in neural networks.

It takes a number as input and converts it into a number between **0 and 1**.

Examples:

- Input `-3` → output about `0.0474`
- Input `0` → output `0.5`
- Input `3` → output about `0.9526`

The input can be any real number: negative, zero, or positive.

The output is always strictly between `0` and `1`.

---

## 2. The Sigmoid Formula

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

Read this as:

“Sigmoid of x equals one divided by one plus e to the power of negative x.”

### What does each symbol mean?

- `x` = the input number
- `e` = a mathematical constant, approximately `2.71828`
- `-x` = the negative of the input
- `e^(-x)` = e raised to the power of negative x
- `σ(x)` = the output of the Sigmoid function

You do not need to memorize the value of `e`. A calculator or Python can calculate it.

---

## 3. Calculate Sigmoid Step by Step

### Example A: Input is 0

Formula:

\[
\sigma(0)=\frac{1}{1+e^{-0}}
\]

Step 1: Calculate the negative input.

\[
-0=0
\]

Step 2: Calculate the power.

\[
e^0=1
\]

Step 3: Add 1.

\[
1+1=2
\]

Step 4: Divide.

\[
\frac{1}{2}=0.5
\]

**Answer:**

\[
\sigma(0)=0.5
\]

So, an input of `0` becomes `0.5`.

---

### Example B: Input is 2

\[
\sigma(2)=\frac{1}{1+e^{-2}}
\]

Step 1: Calculate the negative input.

\[
-2=-2
\]

Step 2: Calculate the power.

\[
e^{-2}\approx0.1353
\]

Step 3: Add 1.

\[
1+0.1353=1.1353
\]

Step 4: Divide.

\[
\frac{1}{1.1353}\approx0.8808
\]

**Answer:**

\[
\sigma(2)\approx0.8808
\]

So, an input of `2` becomes approximately `0.8808`.

---

### Example C: Input is -2

\[
\sigma(-2)=\frac{1}{1+e^{-(-2)}}
\]

Step 1: Negative of a negative number becomes positive.

\[
-(-2)=2
\]

Step 2: Calculate the power.

\[
e^2\approx7.3891
\]

Step 3: Add 1.

\[
1+7.3891=8.3891
\]

Step 4: Divide.

\[
\frac{1}{8.3891}\approx0.1192
\]

**Answer:**

\[
\sigma(-2)\approx0.1192
\]

So, an input of `-2` becomes approximately `0.1192`.

---

## 4. Important Sigmoid Values

| Input `x` | Sigmoid output, approximately |
|---:|---:|
| -10 | 0.000045 |
| -5 | 0.0067 |
| -3 | 0.0474 |
| -2 | 0.1192 |
| -1 | 0.2689 |
| 0 | 0.5000 |
| 1 | 0.7311 |
| 2 | 0.8808 |
| 3 | 0.9526 |
| 5 | 0.9933 |
| 10 | 0.99995 |

Notice:

- Negative inputs produce outputs below `0.5`.
- Input `0` produces output `0.5`.
- Positive inputs produce outputs above `0.5`.
- Very negative inputs produce outputs close to `0`.
- Very positive inputs produce outputs close to `1`.

---

## 5. Why Does Sigmoid Output Stay Between 0 and 1?

Look at the formula:

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

The value `e^(-x)` is always positive.

Therefore:

\[
1+e^{-x}>1
\]

The denominator is always greater than `1`.

So the fraction:

\[
\frac{1}{1+e^{-x}}
\]

must be greater than `0` and less than `1`.

That is why Sigmoid’s output is always between `0` and `1`.

It never outputs exactly `0` or exactly `1` for a finite input, although it can get extremely close.

---

## 6. What Happens as the Input Changes?

Sigmoid is an increasing function.

That means:

- If the input increases, the output increases.
- If the input decreases, the output decreases.

Example:

| Input | Output |
|---:|---:|
| -2 | 0.1192 |
| -1 | 0.2689 |
| 0 | 0.5000 |
| 1 | 0.7311 |
| 2 | 0.8808 |

The output does **not** increase by the same amount each time.

For example:

- From input `-2` to `-1`, output increases by about `0.1497`.
- From input `0` to `1`, output increases by about `0.2311`.
- From input `1` to `2`, output increases by about `0.1497`.

Sigmoid is curved, not a straight line.

---

## 7. Sigmoid’s Graph Shape

Sigmoid has an **S-shaped curve**.

- Far on the left, the curve gets close to `0`.
- In the middle, it passes through `(0, 0.5)`.
- Far on the right, it gets close to `1`.

The curve is steepest around input `0`.

It becomes flatter when the input is very negative or very positive.

This means a small input change near `0` can make a larger output change than the same input change far away from `0`.

---

## 8. Sigmoid and Probability in Binary Classification

Binary classification means choosing between two classes.

Examples:

- Spam / not spam
- Fraud / not fraud
- Cat / not cat
- Disease detected / not detected

A neural network may produce a raw output called a **logit**.

A logit can be any real number, such as:

`-4`, `-1`, `0`, `2`, `7`

The logit is not itself a probability.

Sigmoid converts the logit into a value between `0` and `1`.

That value can be interpreted as the model’s estimated probability of the chosen positive class.

Example: suppose the positive class is “spam.”

| Logit | Sigmoid output | Interpretation |
|---:|---:|---|
| -3 | 0.0474 | About 4.74% estimated probability of spam |
| 0 | 0.5000 | 50% estimated probability of spam |
| 2 | 0.8808 | About 88.08% estimated probability of spam |
| 4 | 0.9820 | About 98.20% estimated probability of spam |

The class considered “positive” depends on how the problem is defined.

For example, if `1 = spam` and `0 = not spam`, Sigmoid estimates the probability of spam.

---

## 9. Sigmoid Does Not Make the Final Class Decision by Itself

Sigmoid produces a probability-like value.

A separate **decision threshold** is used to choose the class.

A common threshold is `0.5`.

Using:

- Output `>= 0.5` → predict class `1`
- Output `< 0.5` → predict class `0`

Example:

| Sigmoid output | Threshold | Predicted class |
|---:|---:|---:|
| 0.12 | 0.5 | 0 |
| 0.49 | 0.5 | 0 |
| 0.50 | 0.5 | 1 |
| 0.81 | 0.5 | 1 |

The threshold can be changed depending on the problem.

For example, in fraud detection, we may choose a lower threshold to catch more possible fraud cases, even if that creates more false alarms.

**Sigmoid converts the logit. The threshold turns the probability into a class prediction.**

---

## 10. Why Is 0.5 the Middle Point?

Sigmoid’s formula is:

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

At `x = 0`:

\[
\sigma(0)=0.5
\]

Also:

- Negative logits produce values below `0.5`.
- Positive logits produce values above `0.5`.

Therefore, using a threshold of `0.5` is equivalent to deciding:

- Logit below `0` → class `0`
- Logit at or above `0` → class `1`

This is a common default, not a rule that every problem must use.

---

## 11. Sigmoid in a Neural Network

A neural network may look like this:

`Input → Hidden layer → Final Linear layer → Sigmoid → Output`

Example:

```python
model = nn.Sequential(
    nn.Linear(3, 4),
    nn.ReLU(),
    nn.Linear(4, 1),
    nn.Sigmoid()
)
```

What happens?

1. The input contains 3 features per example.
2. `Linear(3, 4)` produces 4 values.
3. ReLU is applied to those 4 values.
4. `Linear(4, 1)` produces one raw output, called a logit.
5. Sigmoid converts that one logit into a value between `0` and `1`.

If the final Linear layer produces `2.0`, Sigmoid converts it to approximately `0.8808`.

The network’s output shape is one value per example.

For a batch of 8 examples, the final output might have shape:

`[8, 1]`

That means 8 examples, each with one output.

---

## 12. Sigmoid in PyTorch

### Applying Sigmoid directly

```python
import torch
import torch.nn as nn

logits = torch.tensor([-2.0, 0.0, 2.0])

sigmoid = nn.Sigmoid()
probabilities = sigmoid(logits)

print(probabilities)
```

Approximate output:

```text
tensor([0.1192, 0.5000, 0.8808])
```

Each input value is transformed separately.

- `-2.0` becomes about `0.1192`
- `0.0` becomes `0.5`
- `2.0` becomes about `0.8808`

### Using the functional version

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([-2.0, 0.0, 2.0])
probabilities = torch.sigmoid(logits)

print(probabilities)
```

`torch.sigmoid()` performs the same Sigmoid operation.

---

## 13. A Complete Tiny Binary-Classification Example

```python
import torch
import torch.nn as nn

# One raw model output (logit)
logit = torch.tensor([2.0])

# Convert logit to probability
probability = torch.sigmoid(logit)

# Use 0.5 as the decision threshold
prediction = probability >= 0.5

print("Logit:", logit.item())
print("Probability:", probability.item())
print("Predicted class:", prediction.item())
```

Approximate output:

```text
Logit: 2.0
Probability: 0.8808
Predicted class: True
```

Here, `True` means the model predicts class `1`.

If class `1` means “spam,” the model predicts spam.

---

## 14. Sigmoid Derivative (The Rate of Change)

The derivative tells us how much Sigmoid’s output changes when its input changes by a very small amount.

The derivative is:

\[
\sigma'(x)=\sigma(x)(1-\sigma(x))
\]

This formula uses the Sigmoid output itself.

### Example A: Input is 0

We know:

\[
\sigma(0)=0.5
\]

Then:

\[
\sigma'(0)=0.5(1-0.5)
\]

\[
=0.5\times0.5
\]

\[
=0.25
\]

So the derivative at `0` is `0.25`.

This is the largest possible derivative of Sigmoid.

### Example B: Input is 2

We know:

\[
\sigma(2)\approx0.8808
\]

Then:

\[
\sigma'(2)=0.8808(1-0.8808)
\]

\[
=0.8808\times0.1192
\]

\[
\approx0.1050
\]

The derivative is smaller than it was at `0`.

### Example C: Input is 10

Sigmoid of `10` is approximately `0.99995`.

\[
\sigma'(10)\approx0.99995(1-0.99995)
\]

\[
\approx0.000045
\]

The derivative is extremely small.

---

## 15. Why Can Sigmoid Cause Vanishing Gradients?

During neural-network training, gradients help the network adjust its weights.

Sigmoid’s derivative is:

- Largest at `0`, where it is `0.25`
- Very small for very negative inputs
- Very small for very positive inputs

When the input is far from `0`, Sigmoid becomes almost flat.

A nearly flat curve has a derivative close to `0`.

During backpropagation, gradients are multiplied through layers. If many small values are multiplied together, the resulting gradient can become extremely small.

This is called the **vanishing-gradient problem**.

When gradients become too small, earlier layers may learn very slowly.

This is one reason ReLU and other activation functions are often preferred in hidden layers of deep networks.

---

## 16. Why Sigmoid Is Often Used at the Output, but Less Often in Hidden Layers

### Output layer

For binary classification, we often need one output representing the estimated probability of class `1`.

Sigmoid is useful because it converts one logit into a value between `0` and `1`.

### Hidden layers

Sigmoid is less commonly used in deep hidden layers because:

1. Its output is always positive.
2. Its derivative can become very small.
3. It can cause vanishing gradients.
4. ReLU-family activations often make deep networks easier to train.

Sigmoid is still important to understand, especially for binary classification.

---

## 17. Sigmoid Versus ReLU

| Feature | Sigmoid | ReLU |
|---|---|---|
| Formula | `1 / (1 + exp(-x))` | `max(0, x)` |
| Output range | Between `0` and `1` | `0` to positive infinity |
| Negative input | Produces a value above `0` but below `0.5` | Produces `0` |
| Input `0` | `0.5` | `0` |
| Positive input | Produces a value below `1` | Keeps the input unchanged |
| Common use | Binary-classification output | Hidden layers |

Examples:

| Input | Sigmoid | ReLU |
|---:|---:|---:|
| -2 | 0.1192 | 0 |
| 0 | 0.5000 | 0 |
| 2 | 0.8808 | 2 |

Sigmoid compresses the input into a small range.

ReLU removes negative values and leaves positive values unchanged.

---

## 18. Sigmoid Versus Softmax

These functions are related but are commonly used in different situations.

### Sigmoid

Often used for binary classification with one output logit.

Example:

`logit → Sigmoid → probability of class 1`

### Softmax

Often used for choosing among multiple mutually exclusive classes.

Example: an image must be classified as one of:

- Cat
- Dog
- Bird

Softmax converts several logits into probabilities that add up to `1`.

**Important distinction:**

- Sigmoid applied to each output does not force multiple outputs to add up to `1`.
- Softmax makes the outputs add up to `1`.

For a problem where several labels can independently be true at the same time, Sigmoid may be used for each label.

---

## 19. Sigmoid and Binary Cross-Entropy

For binary classification, a common loss function is **binary cross-entropy**.

The target label is usually:

- `y = 1` for the positive class
- `y = 0` for the negative class

The loss using a predicted probability `p` is:

\[
L=-[y\log(p)+(1-y)\log(1-p)]
\]

Here:

- `y` is the correct label
- `p` is the predicted probability
- `log` is the natural logarithm

### Example: Correct label is 1

Suppose:

\[
y=1,\quad p=0.8
\]

Then:

\[
L=-[1\log(0.8)+(1-1)\log(1-0.8)]
\]

Since `1 - 1 = 0`:

\[
L=-\log(0.8)
\]

\[
L\approx0.2231
\]

The model assigned a high probability to the correct class, so the loss is relatively small.

### Example: Correct label is 1, but prediction is 0.1

\[
y=1,\quad p=0.1
\]

\[
L=-\log(0.1)
\]

\[
L\approx2.3026
\]

The model assigned a low probability to the correct class, so the loss is much larger.

### Example: Correct label is 0

Suppose:

\[
y=0,\quad p=0.2
\]

Then:

\[
L=-[0\log(0.2)+(1-0)\log(1-0.2)]
\]

\[
L=-\log(0.8)
\]

\[
L\approx0.2231
\]

The model assigned a low probability to class `1`, which is good because the correct class is `0`.

---

## 20. Important PyTorch Training Detail: `BCEWithLogitsLoss`

PyTorch provides:

```python
nn.BCEWithLogitsLoss()
```

This combines Sigmoid and binary cross-entropy in a numerically stable operation.

When using `BCEWithLogitsLoss`:

- Give it the raw logits from the model.
- Do **not** apply Sigmoid inside the model before the loss.
- Apply Sigmoid later if you want to view the probabilities.

Example:

```python
import torch
import torch.nn as nn

model = nn.Linear(3, 1)
criterion = nn.BCEWithLogitsLoss()

inputs = torch.tensor([[1.0, 2.0, 3.0]])
labels = torch.tensor([[1.0]])

logits = model(inputs)
loss = criterion(logits, labels)

probabilities = torch.sigmoid(logits)

print("Logits:", logits)
print("Probabilities:", probabilities)
print("Loss:", loss)
```

The model produces raw logits.

`BCEWithLogitsLoss` handles the Sigmoid calculation internally in a stable way for calculating the loss.

Do not do this:

```python
probabilities = torch.sigmoid(logits)
loss = criterion(probabilities, labels)
```

That would pass probabilities to a loss function that expects logits.

---

## 21. Common Mistakes to Avoid

1. **Thinking Sigmoid outputs only `0` or `1`.**  
   It usually outputs values between them, such as `0.37` or `0.91`.

2. **Thinking Sigmoid itself chooses the class.**  
   It converts the logit. A threshold is used to choose the class.

3. **Thinking the input must already be between `0` and `1`.**  
   The input can be any real number.

4. **Thinking Sigmoid output is always exactly a probability.**  
   It is interpreted as an estimated probability in the binary-classification setup, but whether it is well-calibrated depends on the model and data.

5. **Applying Sigmoid before `BCEWithLogitsLoss`.**  
   Pass raw logits to `BCEWithLogitsLoss`.

6. **Using Sigmoid for every hidden layer by default.**  
   It can cause vanishing gradients in deep networks.

7. **Confusing Sigmoid with Softmax.**  
   Sigmoid does not make multiple outputs add up to `1`; Softmax does.

---

## 22. Quick Summary

- Sigmoid is an activation function.
- Formula: `1 / (1 + exp(-x))`.
- It converts any real input into a value strictly between `0` and `1`.
- `Sigmoid(0) = 0.5`.
- Negative inputs produce outputs below `0.5`.
- Positive inputs produce outputs above `0.5`.
- It is commonly used to convert a binary classifier’s final logit into an estimated probability.
- A threshold, often `0.5`, is used to turn that value into class `0` or `1`.
- Its derivative is `Sigmoid(x) * (1 - Sigmoid(x))`.
- Its derivative becomes very small for large positive or negative inputs, which can contribute to vanishing gradients.
- `BCEWithLogitsLoss` combines Sigmoid and binary cross-entropy; pass it raw logits.

---

## 23. Practice Calculations

Try calculating these using:

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

1. Calculate `Sigmoid(1)`.
2. Calculate `Sigmoid(-1)`.
3. Calculate `Sigmoid(3)`.
4. If the logit is `-2`, what is the Sigmoid output approximately?
5. If the output is `0.73` and the threshold is `0.5`, which class is predicted?
6. Why is `Sigmoid(0)` equal to `0.5`?
7. What is the derivative of Sigmoid when its output is `0.5`?
