# Tanh Activation Function — Notes

## 1. What is Tanh?

Tanh is an activation function used in neural networks.

It takes a number as input and converts it into a number between **-1 and 1**.

- Negative input → negative output
- Zero input → zero output
- Positive input → positive output

Examples:

| Input | Tanh output (approximately) |
|---:|---:|
| -2 | -0.964 |
| -1 | -0.762 |
| 0 | 0 |
| 1 | 0.762 |
| 2 | 0.964 |

## 2. Tanh formula

\[
\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}
\]

You do not need to memorize how to calculate this formula immediately. First understand what it does:

**Tanh changes an input into an output between -1 and 1.**

## 3. Step-by-step calculation: tanh(2)

We want to calculate:

\[
\tanh(2)
\]

### Step 1: Put 2 into the formula

\[
\tanh(2)=\frac{e^2-e^{-2}}{e^2+e^{-2}}
\]

### Step 2: Replace the exponential values

Approximately:

\[
e^2=7.389
\]

\[
e^{-2}=0.135
\]

So:

\[
\tanh(2)\approx\frac{7.389-0.135}{7.389+0.135}
\]

### Step 3: Calculate the top and bottom

\[
7.389-0.135=7.254
\]

\[
7.389+0.135=7.524
\]

Now:

\[
\tanh(2)\approx\frac{7.254}{7.524}
\]

### Step 4: Divide

\[
\tanh(2)\approx0.964
\]

**Final answer:**

\[
\boxed{\tanh(2)\approx0.964}
\]

The input `2` becomes approximately `0.964`.

## 4. What happens with negative input?

For example:

\[
\tanh(-2)\approx-0.964
\]

The output is negative because the input is negative.

Tanh keeps the direction of the input:

- Negative stays negative.
- Zero stays zero.
- Positive stays positive.

## 5. Tanh output range

Tanh outputs are always greater than -1 and less than 1.

\[
-1<\tanh(x)<1
\]

The output can get very close to -1 or 1, but it does not reach either limit.

Examples:

- A very large positive input gives an output close to `1`.
- A very large negative input gives an output close to `-1`.
- An input of `0` gives an output of `0`.

## 6. Tanh compared with Sigmoid

| Feature | Sigmoid | Tanh |
|---|---|---|
| Output range | 0 to 1, not including endpoints | -1 to 1, not including endpoints |
| Output for input 0 | 0.5 | 0 |
| Negative input | Output is between 0 and 0.5 | Output is negative |
| Positive input | Output is between 0.5 and 1 | Output is positive |
| Output centered around 0? | No | Yes |

For the same input `2`:

\[
\operatorname{Sigmoid}(2)\approx0.881
\]

\[
\tanh(2)\approx0.964
\]

Both outputs are positive, but they use different ranges.

## 7. Tanh compared with ReLU

| Feature | ReLU | Tanh |
|---|---|---|
| Output range | 0 and above | -1 to 1 |
| Negative input | Output becomes 0 | Output becomes negative |
| Input 0 | Output is 0 | Output is 0 |
| Positive input | Output equals the input | Output approaches 1 |

Examples for input `-2`:

\[
\operatorname{ReLU}(-2)=0
\]

\[
\tanh(-2)\approx-0.964
\]

ReLU removes negative values. Tanh preserves negative values, but changes their size.

## 8. Important limitation: vanishing gradients

For very large positive or negative inputs, Tanh becomes almost flat.

When the function is almost flat, its gradient becomes very small. During training, this can make learning slower in some parts of the network.

This is called the **vanishing gradient problem**.

## 9. PyTorch example

```python
import torch
import torch.nn as nn

tanh = nn.Tanh()

x = torch.tensor([-2.0, 0.0, 2.0])
output = tanh(x)

print(output)
```

Approximate output:

```text
tensor([-0.9640, 0.0000, 0.9640])
```

Tanh is applied separately to each number.

## 10. Remember

- Tanh is an activation function.
- It converts inputs into values between -1 and 1.
- Negative inputs produce negative outputs.
- Zero produces zero.
- Positive inputs produce positive outputs.
- `tanh(2) ≈ 0.964`.
- Unlike Sigmoid, Tanh is centered around zero.
- Like Sigmoid, Tanh can suffer from vanishing gradients.

## Quick check

What is the approximate output of `tanh(-2)`?

A. `0`  
B. `0.964`  
C. `-0.964`  
D. `-2`
