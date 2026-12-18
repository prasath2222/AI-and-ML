# GRU — Dataset, Network, Gates, Weights, and Biases

## 1. Dataset

We will use the same sequence dataset.

Our goal is to predict the next number based on previous numbers.

| Sequence | Time Step 1 | Time Step 2 | Time Step 3 | Target (Y) |
|---|---:|---:|---:|---:|
| Row 1 | 2 | 4 | 6 | 8 |
| Row 2 | 4 | 6 | 8 | 10 |
| Row 3 | 6 | 8 | 10 | 12 |
| Row 4 | 8 | 10 | 12 | 14 |
| Row 5 | 10 | 12 | 14 | 16 |

### Important

- Each row represents one complete sequence.
- Each sequence has 3 time steps.
- Each time step contains 1 input feature.
- The target is the next number we want to predict.

For Row 1:

`Input sequence = [2, 4, 6]`

`Actual Y = 8`

---

## 2. What Is GRU?

GRU stands for:

**Gated Recurrent Unit**

GRU is another improved type of RNN.

Like LSTM, GRU uses gates to control information and manage memory.

However, GRU is simpler than LSTM.

### Main Difference

**RNN:**

Uses one hidden state to carry information between time steps.

**LSTM:**

Uses two states:
- Hidden State
- Cell State

It uses four gate-related calculations.

**GRU:**

Uses only one state:
- Hidden State

It uses two gates:
1. Reset Gate
2. Update Gate

GRU does not maintain a separate cell state.

---

## 3. Understanding GRU Gates

GRU has two important gates and one candidate hidden state.

### 1. Reset Gate

Decides how much information from the previous hidden state should be used when creating new candidate information.

In simple words:

It controls how much previous memory is considered when processing new input.

### 2. Update Gate

Controls how much previous hidden-state information should be retained and how much new candidate information should be used.

In simple words:

It controls the balance between previous memory and new information.

### 3. Candidate Hidden State

Creates new candidate information using:
- Current input.
- Previous hidden state controlled by the reset gate.

This candidate information can be combined with the previous hidden state to produce the new hidden state.

---

## 4. Understanding GRU Time Steps

Our input sequence:

`[2, 4, 6]`

Initial hidden state:

`h0 = 0`

The GRU processes the sequence in this order:

```text
Time Step 1
Input = 2
Previous Hidden State = h0
       ↓
Reset Gate
       ↓
Update Gate
       ↓
Candidate Hidden State
       ↓
New Hidden State = h1


Time Step 2
Input = 4
Previous Hidden State = h1
       ↓
Reset Gate
       ↓
Update Gate
       ↓
Candidate Hidden State
       ↓
New Hidden State = h2


Time Step 3
Input = 6
Previous Hidden State = h2
       ↓
Reset Gate
       ↓
Update Gate
       ↓
Candidate Hidden State
       ↓
New Hidden State = h3
```

Important:

- GRU reuses the previous hidden state at every time step.
- The reset gate controls how much previous memory contributes to candidate information.
- The update gate controls the combination of previous memory and new candidate information.
- The same GRU weights are reused across all time steps.

Unlike LSTM, GRU does not have a separate cell state.

---

## 5. GRU Weights and Biases

GRU has three important groups of weights.

### Reset Gate Weights

Connect current input and previous hidden state to the reset gate.

### Update Gate Weights

Connect current input and previous hidden state to the update gate.

### Candidate Hidden State Weights

Connect current input and reset-controlled previous hidden state to the candidate hidden state.

Each group has its own trainable weights and biases.

Therefore, GRU has more trainable parameters than a basic RNN, but fewer than a comparable LSTM in many configurations.

---

# GRU — Forward Propagation

## 1. Numerical Example

To understand the calculations easily, we will use:

- 1 input feature.
- 1 hidden neuron.
- 1 hidden-state value.

We will manually select starting weights and biases.

These are demonstration values, not trained model parameters.

Input sequence:

`[2, 4, 6]`

Initial hidden state:

`h0 = 0`

## 2. GRU Formulas

We use the following GRU equations.

### Reset Gate

`r = sigmoid(Input × Wr + Previous Hidden × Ur + br)`

Controls how much previous hidden-state information is used to create the candidate hidden state.

### Update Gate

`z = sigmoid(Input × Wz + Previous Hidden × Uz + bz)`

Controls how much previous hidden-state information is retained.

### Candidate Hidden State

`n = tanh(Input × Wn + (Reset Gate × Previous Hidden) × Un + bn)`

Creates new candidate information.

### New Hidden State

`h = (1 - Update Gate) × Candidate Hidden State + Update Gate × Previous Hidden State`

Combines previous memory and new candidate information.

Important:

- Sigmoid produces values between 0 and 1.
- tanh produces values between -1 and +1.

The update-gate formula above follows the convention used by PyTorch GRU.

---

## 3. Starting Weights and Biases

For this numerical example, we select:

| Gate | Input Weight | Recurrent Weight | Bias |
|---|---:|---:|---:|
| Reset Gate | 0.2 | 0.1 | 0 |
| Update Gate | 0.1 | 0.1 | 0 |
| Candidate Hidden State | 0.3 | 0.1 | 0 |

These values are used only to demonstrate forward propagation.

---

## 4. Time Step 1

Current input:

`x1 = 2`

Previous hidden state:

`h0 = 0`

### Step 1: Calculate Reset Gate

`r1 = sigmoid((2 × 0.2) + (0 × 0.1) + 0)`

`= sigmoid(0.4)`

`≈ 0.5987`

### Step 2: Calculate Update Gate

`z1 = sigmoid((2 × 0.1) + (0 × 0.1) + 0)`

`= sigmoid(0.2)`

`≈ 0.5498`

### Step 3: Calculate Candidate Hidden State

`n1 = tanh((2 × 0.3) + (0.5987 × 0 × 0.1))`

`= tanh(0.6)`

`≈ 0.5370`

### Step 4: Calculate New Hidden State

`h1 = ((1 - z1) × n1) + (z1 × h0)`

`= ((1 - 0.5498) × 0.5370) + (0.5498 × 0)`

`≈ 0.2418`

Final hidden state after Time Step 1:

`h1 = 0.2418`

---

## 5. Time Step 2

Current input:

`x2 = 4`

Previous hidden state:

`h1 = 0.2418`

### Step 1: Reset Gate

`r2 = sigmoid((4 × 0.2) + (0.2418 × 0.1))`

`≈ 0.6951`

### Step 2: Update Gate

`z2 = sigmoid((4 × 0.1) + (0.2418 × 0.1))`

`≈ 0.6045`

### Step 3: Candidate Hidden State

`n2 = tanh((4 × 0.3) + (0.6951 × 0.2418 × 0.1))`

`≈ 0.8387`

### Step 4: New Hidden State

`h2 = ((1 - z2) × n2) + (z2 × h1)`

`≈ 0.4779`

Final hidden state after Time Step 2:

`h2 = 0.4779`

---

## 6. Time Step 3

Current input:

`x3 = 6`

Previous hidden state:

`h2 = 0.4779`

### Step 1: Reset Gate

`r3 = sigmoid((6 × 0.2) + (0.4779 × 0.1))`

`≈ 0.7769`

### Step 2: Update Gate

`z3 = sigmoid((6 × 0.1) + (0.4779 × 0.1))`

`≈ 0.6565`

### Step 3: Candidate Hidden State

`n3 = tanh((6 × 0.3) + (0.7769 × 0.4779 × 0.1))`

`≈ 0.9505`

### Step 4: New Hidden State

`h3 = ((1 - z3) × n3) + (z3 × h2)`

`≈ 0.6402`

Final hidden state after Time Step 3:

`h3 = 0.6402`

---

## 7. Understanding the Complete Numerical Result

| Time Step | Input | Reset Gate | Update Gate | Candidate | Hidden State |
|---|---:|---:|---:|---:|---:|
| T1 | 2 | 0.5987 | 0.5498 | 0.5370 | 0.2418 |
| T2 | 4 | 0.6951 | 0.6045 | 0.8387 | 0.4779 |
| T3 | 6 | 0.7769 | 0.6565 | 0.9505 | 0.6402 |

For the complete sequence `[2, 4, 6]`:

- Three hidden-state results are produced.
- The final hidden state is `0.6402`.
- The final hidden state is used by the output layer to make a prediction.

---

## 8. Calculate Prediction

After processing the complete sequence, we take the final hidden state.

`Final Hidden State → Output Layer`

Formula:

`Prediction = (Final Hidden State × Output Weight) + Output Bias`

The output layer produces one prediction for the sequence.

---

## 9. Compare Prediction With Actual Value

| Value | Result |
|---|---:|
| Prediction | Model output |
| Actual Y | 8 |

`Difference = Prediction - Actual`

---

## 10. Calculate Loss

We use Mean Squared Error.

`MSE = (Prediction - Actual Y)²`

The loss measures how far the prediction is from the actual value.

---

# GRU — Backpropagation Through Time (BPTT)

## 1. What Is BPTT?

GRU processes information across multiple time steps.

During training, gradients travel backward through those time steps.

This is called:

**Backpropagation Through Time (BPTT)**

## 2. Forward Propagation

Our sequence:

`[2, 4, 6]`

```text
Time Step 1
Input 2
   ↓
Reset Gate + Update Gate
   ↓
Candidate Hidden State
   ↓
Hidden State 1
   ↓
Time Step 2
Input 4 + Previous Hidden State
   ↓
Reset Gate + Update Gate
   ↓
Candidate Hidden State
   ↓
Hidden State 2
   ↓
Time Step 3
Input 6 + Previous Hidden State
   ↓
Reset Gate + Update Gate
   ↓
Candidate Hidden State
   ↓
Hidden State 3
   ↓
Prediction
   ↓
Loss
```

## 3. Backpropagation Through Time

Gradients travel in the opposite direction.

```text
Loss
  ↓
Output Layer
  ↓
GRU Time Step 3
  ↓
GRU Time Step 2
  ↓
GRU Time Step 1
```

The model calculates how each time step contributed to the final error.

## 4. Which Parameters Receive Gradients?

During BPTT, the model calculates gradients for:

- Reset gate weights and biases.
- Update gate weights and biases.
- Candidate hidden-state weights and biases.
- Output layer weights and bias.

Important:

GRU reuses the same weights at every time step.

Therefore, gradient contributions from different time steps are combined to update the shared weights.

---

# GRU — Optimizer and Gradient Descent

## 1. What Does an Optimizer Do?

After BPTT, the model has calculated gradients.

The optimizer uses those gradients to update trainable parameters.

Main goal:

`Reduce the loss by updating weights and biases.`

## 2. Gradient Descent

Formula:

`New Weight = Old Weight - (Learning Rate × Gradient)`

## 3. Which Parameters Are Updated?

1. Reset gate weights and biases.
2. Update gate weights and biases.
3. Candidate hidden-state weights and biases.
4. Output layer weights and bias.

## 4. What Happens After Updating?

1. Perform forward propagation again.
2. Process the input sequence.
3. Calculate a new prediction.
4. Calculate the new loss.
5. Perform backpropagation.
6. Update weights and biases.

The goal is to reduce the loss over training.

---

# GRU — Complete Training Cycle

```text
Input Sequence
      ↓
GRU Time Step 1
      ↓
Reset Gate + Update Gate
      ↓
Candidate Hidden State
      ↓
New Hidden State
      ↓
GRU Time Step 2
      ↓
Reset Gate + Update Gate
      ↓
Candidate Hidden State
      ↓
New Hidden State
      ↓
GRU Time Step 3
      ↓
Reset Gate + Update Gate
      ↓
Candidate Hidden State
      ↓
New Hidden State
      ↓
Prediction
      ↓
Calculate Loss
      ↓
Backpropagation Through Time
      ↓
Calculate Gradients
      ↓
Optimizer
      ↓
Update Weights and Biases
      ↓
Forward Propagation Again
```

---

# GRU — PyTorch Implementation

## 1. Import PyTorch

```python
import torch
import torch.nn as nn
```

## 2. Prepare Training Data

```python
X = torch.tensor([
    [[2.0], [4.0], [6.0]],
    [[4.0], [6.0], [8.0]],
    [[6.0], [8.0], [10.0]],
    [[8.0], [10.0], [12.0]],
    [[10.0], [12.0], [14.0]]
])

actual_y = torch.tensor([
    [8.0],
    [10.0],
    [12.0],
    [14.0],
    [16.0]
])
```

Input shape:

`[5, 3, 1]`

- 5 = sequences.
- 3 = time steps per sequence.
- 1 = input feature per time step.

## 3. Create GRU Model

Network:

`1 input feature → 3 hidden neurons → 1 output`

```python
class SimpleGRU(nn.Module):

    def __init__(self):
        super().__init__()

        self.gru = nn.GRU(
            input_size=1,
            hidden_size=3,
            batch_first=True
        )

        self.output = nn.Linear(3, 1)

    def forward(self, x):

        output, hidden = self.gru(x)

        final_hidden = hidden.squeeze(0)

        prediction = self.output(final_hidden)

        return prediction
```

### Understanding nn.GRU()

`input_size=1`

Each time step contains one input feature.

`hidden_size=3`

Each time step produces three hidden-state values.

`batch_first=True`

The input order is:

`[Batch Size, Sequence Length, Input Features]`

## 4. Understand GRU Output Shapes

```python
output, hidden = self.gru(x)
```

### Output Shape

`[5, 3, 3]`

- 5 = sequences.
- 3 = time steps.
- 3 = hidden-state values at each time step.

### Hidden Shape

`[1, 5, 3]`

- 1 = GRU layer.
- 5 = sequences.
- 3 = final hidden-state values per sequence.

Important:

`output` contains hidden-state results from all time steps.

`hidden` contains only the final hidden-state results for every sequence.

Unlike LSTM, GRU does not return a separate cell state.

## 5. Squeeze

```python
final_hidden = hidden.squeeze(0)
```

Shape changes:

`[1, 5, 3] → [5, 3]`

We remove the single GRU layer dimension.

We retain all 5 sequences and their 3 final hidden-state values.

## 6. Output Layer

```python
self.output = nn.Linear(3, 1)
```

Input:

`[5, 3]`

Output:

`[5, 1]`

One prediction for each sequence.

## 7. Create Model, Loss Function and Optimizer

```python
model = SimpleGRU()

loss_function = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001
)
```

- `nn.GRU()` creates the GRU network.
- `nn.Linear()` creates the output layer.
- `MSELoss()` calculates prediction error.
- `SGD()` updates weights and biases.

## 8. Complete Training Loop

```python
import torch
import torch.nn as nn

# Training data
X = torch.tensor([
    [[2.0], [4.0], [6.0]],
    [[4.0], [6.0], [8.0]],
    [[6.0], [8.0], [10.0]],
    [[8.0], [10.0], [12.0]],
    [[10.0], [12.0], [14.0]]
])

actual_y = torch.tensor([
    [8.0],
    [10.0],
    [12.0],
    [14.0],
    [16.0]
])


# Create GRU model
class SimpleGRU(nn.Module):

    def __init__(self):
        super().__init__()

        self.gru = nn.GRU(
            input_size=1,
            hidden_size=3,
            batch_first=True
        )

        self.output = nn.Linear(3, 1)

    def forward(self, x):

        output, hidden = self.gru(x)

        final_hidden = hidden.squeeze(0)

        prediction = self.output(final_hidden)

        return prediction


# Create model
model = SimpleGRU()

# Loss function
loss_function = nn.MSELoss()

# Optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001
)


# Training loop
epochs = 200

for epoch in range(epochs):

    # Forward pass
    prediction = model(X)

    # Calculate loss
    loss = loss_function(prediction, actual_y)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation Through Time
    loss.backward()

    # Update weights and biases
    optimizer.step()

    if (epoch + 1) % 20 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )


# Final prediction
final_prediction = model(X)

print("Final Predictions:", final_prediction.detach())

print("Actual Values:", actual_y)
```

---

# Important Differences — RNN vs LSTM vs GRU

| Feature | RNN | LSTM | GRU |
|---|---|---|---|
| Hidden state | Yes | Yes | Yes |
| Cell state | No | Yes | No |
| Reset gate | No | No | Yes |
| Update gate | No | No | Yes |
| Forget gate | No | Yes | No |
| Input gate | No | Yes | No |
| Output gate | No | Yes | No |
| Candidate state | Hidden-state calculation | Candidate cell state | Candidate hidden state |
| Memory management | Basic hidden state | Hidden + cell state | Gated hidden state |
| Complexity | Simple | More complex | Between RNN and LSTM in many cases |

---

# Important GRU Concepts

## 1. Hidden State

Carries information from previous time steps.

## 2. Reset Gate

Controls how much previous hidden-state information is used when creating candidate information.

## 3. Update Gate

Controls the combination of previous hidden-state information and new candidate information.

## 4. Candidate Hidden State

Creates new candidate information.

## 5. BPTT

Backpropagation Through Time calculates gradients across the sequence.

## 6. Vanishing Gradient

GRU's gates help with learning longer-term dependencies, although they do not completely eliminate vanishing gradients.

## 7. Exploding Gradient

GRU can still experience exploding gradients.

## 8. GRU Applications

- Text processing.
- Language modelling.
- Speech recognition.
- Time-series forecasting.
- Sequential data analysis.
- Stock and cryptocurrency price analysis.

---

**GRU Complete Training Cycle:**

`Sequence Input → Reset Gate → Update Gate → Candidate Hidden State → New Hidden State → Prediction → Loss → BPTT → Optimizer → Updated Parameters`
