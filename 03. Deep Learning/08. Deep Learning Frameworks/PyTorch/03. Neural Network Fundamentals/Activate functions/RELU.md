# ReLU (Rectified Linear Unit)

## 1. What is ReLU?

ReLU is an activation function used in neural networks.

It receives a number and applies this rule:

- If the number is negative, output `0`.
- If the number is zero or positive, keep the number unchanged.

ReLU transforms values. It does not calculate weights, learn weights, or make a prediction by itself.

## 2. ReLU formula

ReLU(x) = max(0, x)

`max(0, x)` means: compare `0` with `x`, then return whichever is larger.

| Input | Calculation | Output |
|---:|---|---:|
| -5 | max(0, -5) | 0 |
| -1 | max(0, -1) | 0 |
| 0 | max(0, 0) | 0 |
| 2 | max(0, 2) | 2 |
| 8 | max(0, 8) | 8 |

Important: ReLU does not restrict values to `0–1`. Positive values can be any size.

## 3. ReLU processes each value separately

Suppose a layer produces:

[-4, 7, 0, -2, 3]

ReLU applies its rule to every value:

- -4 becomes 0
- 7 stays 7
- 0 stays 0
- -2 becomes 0
- 3 stays 3

Result:

[0, 7, 0, 0, 3]

ReLU keeps the same number of values. It changes the values, not the number of values.

## 4. Scratch Python implementation

This implements ReLU using basic Python, without PyTorch.

    def relu(value):
        if value < 0:
            return 0
        else:
            return value

    numbers = [-4, 7, 0, -2, 3]
    outputs = []

    for number in numbers:
        result = relu(number)
        outputs.append(result)

    print(outputs)

Output:

    [0, 7, 0, 0, 3]

### How the code works

1. `relu(value)` receives one number.
2. `if value < 0` checks whether it is negative.
3. If negative, the function returns `0`.
4. Otherwise, it returns the original number.
5. The `for` loop applies the function to every number.
6. `outputs.append(result)` stores each result in the output list.

## 5. Scratch Python using max()

Python has a built-in `max()` function, so ReLU can also be written like this:

    def relu(value):
        return max(0, value)

    print(relu(-4))  # 0
    print(relu(7))   # 7
    print(relu(0))   # 0

This directly matches the formula:

    ReLU(x) = max(0, x)

## 6. ReLU in PyTorch

PyTorch provides ReLU as a ready-made activation function.

    import torch
    import torch.nn as nn

    relu = nn.ReLU()

    x = torch.tensor([-4.0, 7.0, 0.0, -2.0, 3.0])

    y = relu(x)

    print(y)

Output:

    tensor([0., 7., 0., 0., 3.])

### What each line means

- `import torch` imports PyTorch.
- `import torch.nn as nn` imports PyTorch's neural-network tools.
- `nn.ReLU()` creates a ReLU activation function.
- `x` contains the input values.
- `relu(x)` applies ReLU to every value in `x`.
- `y` contains the resulting values.

The scratch Python function and PyTorch ReLU apply the same rule.

## 7. ReLU between Linear layers

ReLU is commonly placed between Linear layers in a neural network.

    model = nn.Sequential(
        nn.Linear(3, 2),
        nn.ReLU(),
        nn.Linear(2, 1)
    )

The flow is:

    3 input features
           ↓
    Linear(3, 2)
           ↓
    2 values
           ↓
    ReLU
           ↓
    2 transformed values
           ↓
    Linear(2, 1)
           ↓
    1 final output

Example:

    First Linear output: [-4, 7]
                    ↓
                  ReLU
                    ↓
                [0, 7]
                    ↓
           Next Linear layer

ReLU does not change the number of values here: it receives 2 values and returns 2 values.

## 8. What ReLU does not do

ReLU does not:

- Count the input features.
- Decide how many neurons a layer has.
- Calculate weights or bias.
- Produce the final prediction by itself.
- Update weights during training.
- Convert every value into a percentage or a `0–1` range.

Its job is simply to apply the ReLU rule to the values it receives.

## 9. Key points to remember

- ReLU means Rectified Linear Unit.
- Formula: `max(0, x)`.
- Negative values become `0`.
- Zero remains `0`.
- Positive values remain unchanged.
- It preserves the number of values it receives.
- In PyTorch, use `nn.ReLU()`.
- It is commonly used between Linear layers.
