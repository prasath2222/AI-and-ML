
# CNN — Numerical Data (1D Convolutional Neural Network)

# 1. Dataset

We want to predict the next day's sales using the previous 5 days.

| Day | Sales (X) |
|---:|---:|
| 1 | 10 |
| 2 | 20 |
| 3 | 30 |
| 4 | 40 |
| 5 | 50 |
| 6 | 60 |
| 7 | 70 |
| 8 | 80 |

Training examples:

| Example | Input X | Actual Y |
|---|---|---:|
| 1 | [10, 20, 30, 40, 50] | 60 |
| 2 | [20, 30, 40, 50, 60] | 70 |
| 3 | [30, 40, 50, 60, 70] | 80 |

- X = Previous 5 days' sales.
- Y = Next day's sales.

Each example contains 5 numerical values.

# 2. CNN Architecture

We use a 1D CNN because our numerical data is arranged in a sequence.

Architecture:

`5 input values → Conv1D → ReLU → Max Pooling → Flatten → Fully Connected → 1 Output`

Detailed structure:

```text
Input: 5 numerical values
          |
          v
     Conv1D Layer
          |
          v
       ReLU
          |
          v
    Max Pooling
          |
          v
       Flatten
          |
          v
   Fully Connected
          |
          v
    Final Prediction
```

# 3. Convolution Filter and Bias

We use:

- Input length = 5
- Input channels = 1
- Number of filters = 1
- Kernel size = 2
- Stride = 1
- Padding = 0

Starting filter weights:

`[0.5, 0.5]`

Filter bias:

`0`

The filter examines two consecutive numerical values at a time.

# 4. Forward Propagation — Convolution

Input:

`[10, 20, 30, 40, 50]`

Filter:

`[0.5, 0.5]`

### First position

`(10 × 0.5) + (20 × 0.5) + 0`

`= 5 + 10`

`= 15`

### Second position

`(20 × 0.5) + (30 × 0.5) + 0`

`= 10 + 15`

`= 25`

### Third position

`(30 × 0.5) + (40 × 0.5) + 0`

`= 15 + 20`

`= 35`

### Fourth position

`(40 × 0.5) + (50 × 0.5) + 0`

`= 20 + 25`

`= 45`

### Convolution Output

`[15, 25, 35, 45]`

Feature map dimensions:

`4`

Formula:

`Output length = floor((Input length + 2 × Padding - Kernel size) / Stride) + 1`

`= floor((5 + 0 - 2) / 1) + 1`

`= 4`

# 5. ReLU Activation

ReLU replaces negative values with zero.

Before ReLU:

`[15, 25, 35, 45]`

After ReLU:

`[15, 25, 35, 45]`

All values are positive, so they remain unchanged.

# 6. Max Pooling

Pooling configuration:

- Pooling size = 2
- Stride = 2

ReLU output:

`[15, 25, 35, 45]`

### First group

`[15, 25]`

Maximum:

`25`

### Second group

`[35, 45]`

Maximum:

`45`

Pooling output:

`[25, 45]`

Output length:

`2`

# 7. Flatten

Before flatten:

`[25, 45]`

After flatten:

`[25, 45]`

Flatten converts the feature maps into a feature vector.

Number of features:

`2`

# 8. Fully Connected Layer

Architecture:

`2 input features → 1 output neuron`

Starting output weights:

`[2, 1]`

Output bias:

`0`

Calculation:

`Prediction = (25 × 2) + (45 × 1) + 0`

`= 50 + 45`

`= 95`

Predicted Y:

`95`

# 9. Compare Prediction With Actual Value

| Value | Result |
|---|---:|
| Prediction | 95 |
| Actual Y | 60 |

Difference:

`95 - 60 = 35`

Prediction is 35 above the actual value.

# 10. Calculate MSE Loss

We use Mean Squared Error.

`MSE = (Prediction - Actual Y)²`

`= (95 - 60)²`

`= 35²`

`= 1225`

Squared error:

`1225`

For this example, there is one training example, so MSE equals its squared error.

---

# CNN — Backpropagation

# 1. Calculate Loss Gradient

MSE:

`(Prediction - Actual Y)²`

Differentiate:

`dLoss/dPrediction = 2 × (Prediction - Actual Y)`

`= 2 × (95 - 60)`

`= 70`

Loss gradient:

`70`

# 2. Output-Weight Gradients

Flattened features:

`[25, 45]`

Output weights:

`[2, 1]`

Output-weight gradient:

`Loss gradient × Flattened feature`

### First output weight

`70 × 25 = 1750`

### Second output weight

`70 × 45 = 3150`

Output-weight gradients:

`[1750, 3150]`

# 3. Output-Bias Gradient

`70 × 1 = 70`

Output-bias gradient:

`70`

# 4. Backpropagation Through Flatten

Flatten only changes tensor shape.

It does not have trainable weights.

Gradients pass back to the pooled features:

### First pooled feature

`70 × 2 = 140`

### Second pooled feature

`70 × 1 = 70`

Gradients:

`[140, 70]`

# 5. Backpropagation Through Max Pooling

Forward pooling:

`[15, 25] → 25`

`[35, 45] → 45`

Max Pooling selected:

- 25 from the second position of the first group.
- 45 from the second position of the second group.

Therefore, gradients return to those selected positions.

Before Max Pooling:

`[15, 25, 35, 45]`

Gradients after Max Pooling:

`[0, 140, 0, 70]`

# 6. Backpropagation Through ReLU

All convolution outputs were positive.

Therefore, ReLU derivative is 1 for every position.

Gradients remain:

`[0, 140, 0, 70]`

# 7. Backpropagation Through Convolution

Filter:

`[0.5, 0.5]`

Input:

`[10, 20, 30, 40, 50]`

Convolution output gradients:

`[0, 140, 0, 70]`

Each filter weight receives contributions from every position where its corresponding input value was used.

### First filter weight gradient

`(0 × 10) + (140 × 20) + (0 × 30) + (70 × 40)`

`= 0 + 2800 + 0 + 2800`

`= 5600`

### Second filter weight gradient

`(0 × 20) + (140 × 30) + (0 × 40) + (70 × 50)`

`= 0 + 4200 + 0 + 3500`

`= 7700`

Filter-weight gradients:

`[5600, 7700]`

# 8. Convolution Bias Gradient

Each convolution output includes the same filter bias.

Therefore, the bias gradient is the sum of the convolution output gradients.

`= 0 + 140 + 0 + 70`

`= 210`

Convolution bias gradient:

`210`

# 9. Final Gradients

### Convolution layer

Filter-weight gradients:

`[5600, 7700]`

Filter-bias gradient:

`210`

### Fully connected layer

Output-weight gradients:

`[1750, 3150]`

Output-bias gradient:

`70`

Total trainable parameters:

- 2 convolution weights
- 1 convolution bias
- 2 output weights
- 1 output bias

Total = 6 trainable parameters.

---

# CNN — Optimizer and Gradient Descent

# 1. Learning Rate

Learning rate:

`0.000001`

We use a small learning rate because the numerical gradients in this example are large.

# 2. Gradient Descent Formula

`New weight = Old weight - (Learning rate × Gradient)`

# 3. Update First Convolution Weight

Old weight:

`0.5`

Gradient:

`5600`

Calculation:

`0.5 - (0.000001 × 5600)`

`= 0.5 - 0.0056`

`= 0.4944`

New weight:

`0.4944`

# 4. Update Second Convolution Weight

Old weight:

`0.5`

Gradient:

`7700`

Calculation:

`0.5 - (0.000001 × 7700)`

`= 0.4923`

New weight:

`0.4923`

# 5. Update Convolution Bias

Old bias:

`0`

Gradient:

`210`

Calculation:

`0 - (0.000001 × 210)`

`= -0.00021`

New bias:

`-0.00021`

# 6. Update First Output Weight

Old weight:

`2`

Gradient:

`1750`

Calculation:

`2 - (0.000001 × 1750)`

`= 1.99825`

New weight:

`1.99825`

# 7. Update Second Output Weight

Old weight:

`1`

Gradient:

`3150`

Calculation:

`1 - (0.000001 × 3150)`

`= 0.99685`

New weight:

`0.99685`

# 8. Update Output Bias

Old bias:

`0`

Gradient:

`70`

Calculation:

`0 - (0.000001 × 70)`

`= -0.00007`

New bias:

`-0.00007`

# 9. What Happens After Updating?

We run forward propagation again using the updated parameters.

The CNN:

1. Receives the numerical input.
2. Applies the updated convolution filter.
3. Applies ReLU.
4. Applies Max Pooling.
5. Flattens the features.
6. Calculates a new prediction.
7. Calculates a new loss.

The goal is to reduce the loss.

**Important:** These manual calculations represent one training example and one gradient update. They are not a complete model evaluation.

---

# CNN — PyTorch Implementation

# 1. Import PyTorch

```python
import torch
import torch.nn as nn
```

# 2. Prepare Numerical Data

```python
X = torch.tensor([
    [10.0, 20.0, 30.0, 40.0, 50.0]
])

Y = torch.tensor([
    [60.0]
])
```

The original input shape:

`(1, 5)`

For Conv1d, we need:

`(Batch size, Input channels, Sequence length)`

Therefore, reshape the input:

```python
X = X.unsqueeze(1)
```

New shape:

`(1, 1, 5)`

Meaning:

- 1 training example.
- 1 input channel.
- 5 sequential values.

# 3. Create CNN Architecture

```python
class SimpleCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=2
        )

        self.relu = nn.ReLU()

        self.pool = nn.MaxPool1d(
            kernel_size=2,
            stride=2
        )

        self.flatten = nn.Flatten()

        self.output = nn.Linear(2, 1)

    def forward(self, x):

        # Convolution
        x = self.conv(x)

        # Activation
        x = self.relu(x)

        # Pooling
        x = self.pool(x)

        # Flatten
        x = self.flatten(x)

        # Final prediction
        prediction = self.output(x)

        return prediction
```

# 4. Create Model, Loss Function and Optimizer

```python
model = SimpleCNN()

loss_function = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.000001
)
```

- `SimpleCNN()` creates the model object.
- `MSELoss()` creates the loss-function object.
- `SGD()` creates the optimizer object.
- `model.parameters()` provides the trainable weights and biases.

PyTorch automatically initializes the convolution filters and output-layer weights.

# 5. Forward Pass

```python
prediction = model(X)

print("Prediction:", prediction)
```

The input passes through the complete CNN architecture.

# 6. Calculate Loss

```python
loss = loss_function(prediction, Y)

print("Loss:", loss.item())
```

# 7. Backpropagation

```python
optimizer.zero_grad()

loss.backward()
```

- `zero_grad()` clears old gradients.
- `backward()` calculates gradients for the convolution and output layers.
- No parameters are updated yet.

# 8. Inspect Gradients

```python
print("Convolution weights:")
print(model.conv.weight.grad)

print("Convolution bias:")
print(model.conv.bias.grad)

print("Output weights:")
print(model.output.weight.grad)

print("Output bias:")
print(model.output.bias.grad)
```

# 9. Update Weights and Biases

```python
optimizer.step()
```

The optimizer updates all trainable parameters using their gradients.

# 10. Calculate New Prediction and Loss

```python
new_prediction = model(X)

new_loss = loss_function(new_prediction, Y)

print("New prediction:", new_prediction.item())
print("New loss:", new_loss.item())
```

---

# Complete CNN Training Code

```python
import torch
import torch.nn as nn

# Numerical dataset
X = torch.tensor([
    [10.0, 20.0, 30.0, 40.0, 50.0],
    [20.0, 30.0, 40.0, 50.0, 60.0],
    [30.0, 40.0, 50.0, 60.0, 70.0]
])

Y = torch.tensor([
    [60.0],
    [70.0],
    [80.0]
])

# Convert input into Conv1d format
X = X.unsqueeze(1)


# Create CNN
class SimpleCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv1d(1, 8, kernel_size=2)

        self.relu = nn.ReLU()

        self.pool = nn.MaxPool1d(
            kernel_size=2,
            stride=2
        )

        self.flatten = nn.Flatten()

        self.output = nn.Linear(8 * 2, 1)

    def forward(self, x):

        # Convolution
        x = self.conv(x)

        # Activation
        x = self.relu(x)

        # Pooling
        x = self.pool(x)

        # Flatten
        x = self.flatten(x)

        # Prediction
        prediction = self.output(x)

        return prediction


# Create model
model = SimpleCNN()

# Create loss function
loss_function = nn.MSELoss()

# Create optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.0001
)


# Training loop
epochs = 100

for epoch in range(epochs):

    # Forward pass
    prediction = model(X)

    # Calculate loss
    loss = loss_function(prediction, Y)

    # Clear old gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights and biases
    optimizer.step()

    # Display progress
    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )


# Final prediction
final_prediction = model(X)

print("Final predictions:")
print(final_prediction.detach())

print("Actual values:")
print(Y)
```

---

# ANN vs CNN — Numerical Data

| Feature | ANN | CNN |
|---|---|---|
| Input | Numerical features | Numerical sequence |
| Main layer | `nn.Linear()` | `nn.Conv1d()` |
| Main operation | Weighted combinations | Sliding filters |
| Weights | Individual connections | Shared filter weights |
| Bias | Per neuron | Per output channel |
| Activation | ReLU | ReLU |
| Pooling | Not normally required | Can reduce sequence length |
| Flatten | Not always required | Often used before linear layers |
| Output | Prediction | Prediction |

# Important CNN Concepts to Learn

1. Numerical sequences.
2. Conv1D.
3. Input channels.
4. Output channels.
5. Filters and kernels.
6. Weight sharing.
7. Kernel size.
8. Stride.
9. Padding.
10. Feature maps.
11. ReLU.
12. Max Pooling.
13. Average Pooling.
14. Flatten.
15. Fully connected layers.
16. Tensor dimensions.
17. Backpropagation through convolution.
18. Gradient calculation.
19. Optimizer.
20. CNN training and evaluation.

# Final Understanding

ANN:

`Input features → Linear layers → Prediction`

CNN:

`Numerical sequence → Convolution filters → Feature maps → Activation → Pooling → Flatten → Linear layer → Prediction`

**Important:** A 1D CNN is particularly useful when numerical values have a meaningful sequence or local relationship, such as stock prices, sensor readings, time-series data and signals.

For ordinary tabular data where columns are independent features, CNN is not automatically the right choice. The data structure should determine the architecture.
