# LSTM — Dataset, Network, Gates, Weights, and Biases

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

## 2. What Is LSTM?

LSTM stands for:

**Long Short-Term Memory**

LSTM is an improved type of RNN.

A basic RNN carries information using a hidden state.

LSTM carries information using two states:

1. Hidden State (h)
2. Cell State (c)

The important difference:

**RNN:**

Uses previous hidden state and current input to calculate the new hidden state.

**LSTM:**

Uses previous hidden state, previous cell state, and current input to calculate new hidden and cell states.

LSTM uses gates to control information.

---

## 3. LSTM Network

Our LSTM has four important gates:

1. Forget Gate
2. Input Gate
3. Candidate Cell State
4. Output Gate

### Forget Gate

Decides how much information from the previous cell state should be retained or forgotten.

### Input Gate

Decides how much new information should be added to the cell state.

### Candidate Cell State

Creates new candidate information that can be added to the cell state.

### Output Gate

Decides how much information from the updated cell state should be used to produce the new hidden state.

### LSTM Memory

LSTM maintains two different states:

| State | Purpose |
|---|---|
| Hidden State (h) | Information exposed to the next time step and next network layer |
| Cell State (c) | Long-term memory carried through the sequence |

---

## 4. Understanding LSTM Time Steps

Our input sequence:

`[2, 4, 6]`

Initial states:

`h0 = 0`

`c0 = 0`

The LSTM processes the sequence in this order:

```text
Time Step 1
Input = 2
Previous Hidden State = h0
Previous Cell State = c0
       ↓
Forget Gate
Input Gate
Candidate Cell State
       ↓
New Cell State = c1
       ↓
Output Gate
       ↓
New Hidden State = h1


Time Step 2
Input = 4
Previous Hidden State = h1
Previous Cell State = c1
       ↓
Four LSTM operations
       ↓
New Cell State = c2
       ↓
New Hidden State = h2


Time Step 3
Input = 6
Previous Hidden State = h2
Previous Cell State = c2
       ↓
Four LSTM operations
       ↓
New Cell State = c3
       ↓
New Hidden State = h3
```

Important:

- The previous hidden state is reused at every time step.
- The previous cell state is also reused at every time step.
- The same LSTM weights are reused across all time steps.
- Both states are updated at every time step.

---

## 5. LSTM Weights and Biases

An LSTM has separate weight groups for its four gates.

Each gate receives:

1. Current input.
2. Previous hidden state.
3. Bias.

### Forget Gate Weights

Connect current input and previous hidden state to the forget gate.

### Input Gate Weights

Connect current input and previous hidden state to the input gate.

### Candidate Cell State Weights

Connect current input and previous hidden state to the candidate cell state.

### Output Gate Weights

Connect current input and previous hidden state to the output gate.

Each gate has its own weights and biases.

Therefore, LSTM has more trainable parameters than a basic RNN with the same input and hidden sizes.

---

# LSTM — Forward Propagation

## 1. Numerical Example

To understand the calculations easily, we will use:

- 1 input feature.
- 1 hidden neuron.
- 1 cell-state value.

We will manually select starting weights and biases.

These are demonstration values, not trained model parameters.

Input sequence:

`[2, 4, 6]`

Initial states:

`h0 = 0`

`c0 = 0`

## 2. LSTM Formulas

LSTM uses four calculations to update its memory.

### Forget Gate

`f = sigmoid(Input × Wf + Previous Hidden × Uf + bf)`

Decides how much previous cell-state information to retain.

### Input Gate

`i = sigmoid(Input × Wi + Previous Hidden × Ui + bi)`

Decides how much new information to add.

### Candidate Cell State

`g = tanh(Input × Wg + Previous Hidden × Ug + bg)`

Creates candidate information for the cell state.

### New Cell State

`c = (f × Previous Cell State) + (i × g)`

Combines retained old information and selected new information.

### Output Gate

`o = sigmoid(Input × Wo + Previous Hidden × Uo + bo)`

Decides how much cell-state information to expose.

### New Hidden State

`h = o × tanh(c)`

Produces the new hidden state.

Important:

- Sigmoid produces values between 0 and 1.
- tanh produces values between -1 and +1.

---

## 3. Starting Weights and Biases

For this numerical example, we select:

| Gate | Input Weight | Recurrent Weight | Bias |
|---|---:|---:|---:|
| Forget | 0.1 | 0.1 | 0 |
| Input | 0.2 | 0.1 | 0 |
| Candidate | 0.3 | 0.1 | 0 |
| Output | 0.4 | 0.1 | 0 |

These values are used only to demonstrate forward propagation.

---

## 4. Time Step 1

Current input:

`x1 = 2`

Previous hidden state:

`h0 = 0`

Previous cell state:

`c0 = 0`

### Step 1: Calculate Forget Gate

`f1 = sigmoid((2 × 0.1) + (0 × 0.1) + 0)`

`= sigmoid(0.2)`

`≈ 0.5498`

### Step 2: Calculate Input Gate

`i1 = sigmoid((2 × 0.2) + (0 × 0.1) + 0)`

`= sigmoid(0.4)`

`≈ 0.5987`

### Step 3: Calculate Candidate Cell State

`g1 = tanh((2 × 0.3) + (0 × 0.1) + 0)`

`= tanh(0.6)`

`≈ 0.5370`

### Step 4: Calculate New Cell State

`c1 = (f1 × c0) + (i1 × g1)`

`= (0.5498 × 0) + (0.5987 × 0.5370)`

`≈ 0.3215`

### Step 5: Calculate Output Gate

`o1 = sigmoid((2 × 0.4) + (0 × 0.1) + 0)`

`= sigmoid(0.8)`

`≈ 0.6900`

### Step 6: Calculate New Hidden State

`h1 = o1 × tanh(c1)`

`= 0.6900 × tanh(0.3215)`

`≈ 0.2145`

Final states after Time Step 1:

`c1 = 0.3215`

`h1 = 0.2145`

---

## 5. Time Step 2

Current input:

`x2 = 4`

Previous hidden state:

`h1 = 0.2145`

Previous cell state:

`c1 = 0.3215`

Now the LSTM reuses the previous hidden and cell states.

### Step 1: Forget Gate

`f2 = sigmoid((4 × 0.1) + (0.2145 × 0.1))`

`≈ 0.6038`

### Step 2: Input Gate

`i2 = sigmoid((4 × 0.2) + (0.2145 × 0.1))`

`≈ 0.6945`

### Step 3: Candidate Cell State

`g2 = tanh((4 × 0.3) + (0.2145 × 0.1))`

`≈ 0.8401`

### Step 4: New Cell State

`c2 = (f2 × c1) + (i2 × g2)`

`= (0.6038 × 0.3215) + (0.6945 × 0.8401)`

`≈ 0.7776`

### Step 5: Output Gate

`o2 = sigmoid((4 × 0.4) + (0.2145 × 0.1))`

`≈ 0.8350`

### Step 6: New Hidden State

`h2 = o2 × tanh(c2)`

`≈ 0.5439`

Final states after Time Step 2:

`c2 = 0.7776`

`h2 = 0.5439`

---

## 6. Time Step 3

Current input:

`x3 = 6`

Previous hidden state:

`h2 = 0.5439`

Previous cell state:

`c2 = 0.7776`

### Step 1: Forget Gate

`f3 = sigmoid((6 × 0.1) + (0.5439 × 0.1))`

`≈ 0.6580`

### Step 2: Input Gate

`i3 = sigmoid((6 × 0.2) + (0.5439 × 0.1))`

`≈ 0.7781`

### Step 3: Candidate Cell State

`g3 = tanh((6 × 0.3) + (0.5439 × 0.1))`

`≈ 0.9522`

### Step 4: New Cell State

`c3 = (f3 × c2) + (i3 × g3)`

`≈ 1.2525`

### Step 5: Output Gate

`o3 = sigmoid((6 × 0.4) + (0.5439 × 0.1))`

`≈ 0.9209`

### Step 6: New Hidden State

`h3 = o3 × tanh(c3)`

`≈ 0.7818`

Final states after Time Step 3:

`c3 = 1.2525`

`h3 = 0.7818`

---

## 7. Understanding the Complete Numerical Result

| Time Step | Input | Cell State | Hidden State |
|---|---:|---:|---:|
| T1 | 2 | 0.3215 | 0.2145 |
| T2 | 4 | 0.7776 | 0.5439 |
| T3 | 6 | 1.2525 | 0.7818 |

The LSTM produces a new cell state and hidden state at every time step.

For the complete sequence `[2, 4, 6]`:

- All three hidden-state results exist.
- All three cell-state results exist.
- The final hidden state is `0.7818`.
- The final cell state is `1.2525`.

The final hidden state is used by the output layer to make a prediction.

---

## 8. Calculate Prediction

After processing the complete sequence, we take the final hidden state.

`Final Hidden State → Output Layer`

For a one-neuron output layer:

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

# LSTM — Backpropagation Through Time

## 1. What Is BPTT?

LSTM processes information across multiple time steps.

During training, gradients travel backward through those time steps.

This is called:

**Backpropagation Through Time (BPTT)**

## 2. Forward Propagation

```text
Input 2
   ↓
LSTM Time Step 1
   ↓
Hidden State 1 + Cell State 1
   ↓
Input 4
   ↓
LSTM Time Step 2
   ↓
Hidden State 2 + Cell State 2
   ↓
Input 6
   ↓
LSTM Time Step 3
   ↓
Hidden State 3 + Cell State 3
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
LSTM Time Step 3
  ↓
LSTM Time Step 2
  ↓
LSTM Time Step 1
```

The model calculates how each time step contributed to the final error.

## 4. Which Parameters Receive Gradients?

During backpropagation, the model calculates gradients for:

- Forget gate weights and biases.
- Input gate weights and biases.
- Candidate cell-state weights and biases.
- Output gate weights and biases.
- Final prediction layer weights and bias.

Important:

The same LSTM weights are reused across all time steps.

Therefore, gradient contributions from different time steps are combined to update the shared weights.

---

# LSTM — Optimizer and Gradient Descent

## 1. What Does an Optimizer Do?

After backpropagation, the model has calculated gradients.

The optimizer uses these gradients to update the trainable parameters.

Main goal:

`Reduce the loss by updating weights and biases.`

## 2. Gradient Descent

Formula:

`New Weight = Old Weight - (Learning Rate × Gradient)`

The same principle applies to all trainable parameters.

## 3. Which Parameters Are Updated?

1. Forget gate weights and biases.
2. Input gate weights and biases.
3. Candidate cell-state weights and biases.
4. Output gate weights and biases.
5. Final output layer weights and bias.

## 4. What Happens After Updating?

1. Perform forward propagation again.
2. Process the input sequence.
3. Calculate a new prediction.
4. Calculate the new loss.
5. Perform backpropagation.
6. Update weights and biases.

The goal is to reduce the loss over training.

---

# LSTM — Complete Training Cycle

```text
Input Sequence
      ↓
LSTM Time Step 1
      ↓
Forget Gate + Input Gate
      ↓
Candidate Cell State
      ↓
New Cell State + Hidden State
      ↓
LSTM Time Step 2
      ↓
Forget Gate + Input Gate
      ↓
Candidate Cell State
      ↓
New Cell State + Hidden State
      ↓
LSTM Time Step 3
      ↓
Forget Gate + Input Gate
      ↓
Candidate Cell State
      ↓
New Cell State + Hidden State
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

# LSTM — PyTorch Implementation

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

## 3. Create LSTM Model

Network:

`1 input feature → 3 hidden neurons → 1 output`

```python
class SimpleLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=3,
            batch_first=True
        )

        self.output = nn.Linear(3, 1)

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        final_hidden = hidden.squeeze(0)

        prediction = self.output(final_hidden)

        return prediction
```

### Understanding nn.LSTM()

`input_size=1`

Each time step contains one input feature.

`hidden_size=3`

Each time step produces three hidden-state values.

`batch_first=True`

The input order is:

`[Batch Size, Sequence Length, Input Features]`

## 4. Understand LSTM Output Shapes

```python
output, (hidden, cell) = self.lstm(x)
```

### Output Shape

`[5, 3, 3]`

- 5 = sequences.
- 3 = time steps.
- 3 = hidden-state values at each time step.

### Hidden Shape

`[1, 5, 3]`

- 1 = LSTM layer.
- 5 = sequences.
- 3 = final hidden-state values per sequence.

### Cell Shape

`[1, 5, 3]`

- 1 = LSTM layer.
- 5 = sequences.
- 3 = final cell-state values per sequence.

Important:

`output` contains all hidden-state results from every time step.

`hidden` contains only the final hidden-state results for every sequence.

`cell` contains only the final cell-state results for every sequence.

## 5. Squeeze

```python
final_hidden = hidden.squeeze(0)
```

Shape changes:

`[1, 5, 3] → [5, 3]`

We remove the single LSTM layer dimension.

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
model = SimpleLSTM()

loss_function = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001
)
```

- `nn.LSTM()` creates the LSTM network.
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


# Create LSTM model
class SimpleLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=3,
            batch_first=True
        )

        self.output = nn.Linear(3, 1)

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        final_hidden = hidden.squeeze(0)

        prediction = self.output(final_hidden)

        return prediction


# Create model
model = SimpleLSTM()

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

# Important Differences — RNN vs LSTM

| Feature | RNN | LSTM |
|---|---|---|
| Hidden state | Yes | Yes |
| Cell state | No | Yes |
| Forget gate | No | Yes |
| Input gate | No | Yes |
| Candidate cell state | No separate gate | Yes |
| Output gate | No | Yes |
| Memory control | Basic hidden-state update | Gate-controlled memory |
| Long-term dependencies | Can struggle | Designed to handle them better |
| Weights | Fewer | More |
| Backpropagation | BPTT | BPTT |

---

# Important LSTM Concepts

## 1. Hidden State

Carries information from the previous time step and produces information for the next time step.

## 2. Cell State

Carries longer-term information through the sequence.

## 3. Forget Gate

Controls how much previous cell-state information is retained.

## 4. Input Gate

Controls how much new information is added to the cell state.

## 5. Candidate Cell State

Creates new candidate information.

## 6. Output Gate

Controls how much cell-state information is used to produce the hidden state.

## 7. Vanishing Gradient

LSTM's gated cell-state pathway helps reduce the vanishing-gradient problem, although it does not eliminate it completely.

## 8. Exploding Gradient

LSTM can still experience exploding gradients.

## 9. LSTM Applications

- Text processing.
- Language modelling.
- Speech recognition.
- Time-series forecasting.
- Sequential data analysis.
- Stock and cryptocurrency price analysis.

---

**LSTM Complete Training Cycle:**

`Sequence Input → Forget Gate → Input Gate → Candidate Cell State → Updated Cell State → Output Gate → Hidden State → Prediction → Loss → BPTT → Optimizer → Updated Parameters`
