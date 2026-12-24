# Leaky ReLU Activation Function — Notes

## 1. What is Leaky ReLU?

Leaky ReLU is an activation function used in neural networks.

It is similar to ReLU, but it allows **small negative values** to pass through instead of turning every negative input into zero.

## 2. The rule

Using a common negative-side multiplier of `0.01`:

- If the input is **zero or positive**, keep it unchanged.
- If the input is **negative**, multiply it by `0.01`.

Formula:

\[
\operatorname{LeakyReLU}(x)=
\begin{cases}
x, & x\geq 0\\
0.01x, & x<0
\end{cases}
\]

The value `0.01` is a common choice, not a fixed rule. It can be set differently.

## 3. Examples

| Input | Calculation | Output |
|---:|---|---:|
| -5 | -5 × 0.01 | -0.05 |
| -2 | -2 × 0.01 | -0.02 |
| -1 | -1 × 0.01 | -0.01 |
| 0 | Keep 0 | 0 |
| 2 | Keep 2 | 2 |
| 5 | Keep 5 | 5 |

### Example: Leaky ReLU(-5)

The input is negative, so multiply it by `0.01`.

\[
-5\times0.01=-0.05
\]

Therefore:

\[
\boxed{\operatorname{LeakyReLU}(-5)=-0.05}
\]

## 4. ReLU compared with Leaky ReLU

| Input | ReLU output | Leaky ReLU output |
|---:|---:|---:|
| -5 | 0 | -0.05 |
| -2 | 0 | -0.02 |
| -1 | 0 | -0.01 |
| 0 | 0 | 0 |
| 2 | 2 | 2 |

**Main difference:**

- ReLU changes negative inputs to `0`.
- Leaky ReLU changes negative inputs to small negative values.
- For positive inputs, both keep the input unchanged.

## 5. Why use Leaky ReLU?

With ReLU, a negative input becomes `0`. Its gradient is also `0` on the negative side, so a neuron can sometimes stop learning through that path. This is often called the **dying ReLU problem**.

Leaky ReLU gives negative inputs a small slope instead of a flat zero output. This allows a small gradient to pass through the negative side and may help prevent that problem.

It does not guarantee that the problem will never happen.

## 6. Important points

- Leaky ReLU is an activation function.
- Positive inputs pass through unchanged.
- Negative inputs become small negative values.
- A common negative-side multiplier is `0.01`.
- The multiplier can be changed.
- Unlike ReLU, Leaky ReLU does not set all negative outputs to zero.
- It can help reduce the dying ReLU problem.

## 7. PyTorch example

```python
import torch
import torch.nn as nn

activation = nn.LeakyReLU(negative_slope=0.01)

x = torch.tensor([-5.0, -2.0, 0.0, 2.0])
output = activation(x)

print(output)
```

Approximate output:

```text
tensor([-0.0500, -0.0200,  0.0000,  2.0000])
```

`negative_slope=0.01` means negative inputs are multiplied by `0.01`.

## 8. Remember

ReLU:
- Negative input → `0`
- Positive input → unchanged

Leaky ReLU:
- Negative input → small negative value
- Positive input → unchanged

## Quick check

Using `negative_slope=0.01`, what is Leaky ReLU of `-5`?

A. `0`  
B. `-0.5`  
C. `-0.05`  
D. `5`
