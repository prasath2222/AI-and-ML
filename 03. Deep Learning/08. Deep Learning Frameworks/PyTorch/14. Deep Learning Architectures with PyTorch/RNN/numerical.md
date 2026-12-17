# RNN — Dataset, Network, Weights, and Biases

## 1. Dataset

We will use a simple sequence dataset.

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
- Each time step contains one input value.
- The RNN processes the values in sequence.
- The target is the next value we want to predict.

For Row 1:

`Input sequence = [2, 4, 6]`

`Actual Y = 8`

## 2. RNN Model

We use this model:

`1 input feature → 2 hidden neurons → 1 output`

The important difference from ANN:

**ANN:**

Processes input features through the network.

**RNN:**

Processes input values one time step at a time and carries information from previous time steps using hidden states.

Our RNN has:

- Input layer: 1 feature
- Hidden layer: 2 neurons
- Output layer: 1 neuron

Hidden neurons:

`H1, H2`

## 3. Understanding Time Steps

Our input sequence:

`[2, 4, 6]`

The RNN processes it in this order:

```text
Time Step 1
Input = 2
     ↓
Hidden State H1

Time Step 2
Input = 4
     ↓
Previous Hidden State + Current Input
     ↓
New Hidden State H2

Time Step 3
Input = 6
     ↓
Previous Hidden State + Current Input
     ↓
New Hidden State H3
```

Important:

The hidden state carries information from previous time steps.

The RNN uses:

`Current Input + Previous Hidden State`

to calculate:

`New Hidden State`

## 4. RNN Weights and Biases

An RNN has two important sets of weights.

### Input-to-Hidden Weights

These weights connect the current input to the hidden neurons.

| Connection | Weight |
|---|---:|
| Input → H1 | 0.5 |
| Input → H2 | 0.3 |

### Hidden-to-Hidden Weights

These weights connect the previous hidden state to the current hidden state.

| Connection | Weight |
|---|---:|
| Previous H1 → Current H1 | 0.2 |
| Previous H2 → Current H1 | 0.1 |
| Previous H1 → Current H2 | 0.1 |
| Previous H2 → Current H2 | 0.2 |

### Hidden Biases

| Hidden Neuron | Bias |
|---|---:|
| H1 | 0 |
| H2 | 0 |

### Output Weights

| Connection | Weight |
|---|---:|
| H1 → Output | 0.5 |
| H2 → Output | 0.5 |

Output bias:

`0`

These are starting values for our example model.

---

# RNN — Forward Propagation

## 1. Dataset: Row 1

| Time Step | Input |
|---|---:|
| T1 | 2 |
| T2 | 4 |
| T3 | 6 |

Actual Y:

`8`

Initial hidden state:

`H0 = [0, 0]`

The initial hidden state is zero because we are starting a new sequence.

## 2. RNN Hidden-State Formula

The RNN calculates its hidden state using:

`New Hidden State = tanh(Input × Input Weight + Previous Hidden State × Recurrent Weight + Bias)`

Important:

- Input Weight = Connects current input to hidden neurons.
- Recurrent Weight = Connects previous hidden state to current hidden neurons.
- Previous Hidden State = Information carried from the previous time step.
- Bias = Additional trainable value.
- tanh = Activation function.

## 3. Time Step 1

Current input:

`X1 = 2`

Previous hidden state:

`H0 = [0, 0]`

Calculate H1:

`H1 = tanh((2 × 0.5) + (0 × 0.2) + (0 × 0.1) + 0)`

`= tanh(1)`

`≈ 0.7616`

Calculate H2:

`H2 = tanh((2 × 0.3) + (0 × 0.1) + (0 × 0.2) + 0)`

`= tanh(0.6)`

`≈ 0.5370`

New hidden state:

`H1 = [0.7616, 0.5370]`

## 4. Time Step 2

Current input:

`X2 = 4`

Previous hidden state:

`[0.7616, 0.5370]`

Calculate the new hidden state using the current input and previous hidden state.

The previous hidden state is not discarded.

It is used again to calculate the next hidden state.

`New Hidden State = tanh(Current Input Contribution + Previous Hidden State Contribution + Bias)`

The resulting hidden state becomes the input memory for the next time step.

## 5. Time Step 3

Current input:

`X3 = 6`

Previous hidden state:

`Hidden state from Time Step 2`

Again, the RNN calculates a new hidden state.

The final hidden state contains information processed from the sequence:

`[2, 4, 6]`

## 6. Calculate Prediction

After processing the complete sequence, we take the final hidden state.

`Final Hidden State → Output Layer`

Formula:

`Prediction = (H1 × Output Weight 1) + (H2 × Output Weight 2) + Output Bias`

The final hidden state is used to calculate the prediction.

## 7. Compare Prediction With Actual Value

| Value | Result |
|---|---:|
| Prediction | Model output |
| Actual Y | 8 |

`Difference = Prediction - Actual`

## 8. Calculate Loss

We use Mean Squared Error.

`MSE = (Prediction - Actual Y)²`

The loss measures how far the prediction is from the actual value.

---

# RNN — Backpropagation Through Time (BPTT)

## 1. What Is BPTT?

In ANN, backpropagation calculates gradients by moving backward through the network.

In RNN, the model processes information across multiple time steps.

Therefore, gradients must travel backward through those time steps.

This is called:

**Backpropagation Through Time (BPTT)**

## 2. Forward Propagation

Our sequence:

`[2, 4, 6]`

Forward processing:

```text
Time Step 1
Input 2
   ↓
Hidden State 1
   ↓
Time Step 2
Input 4 + Previous Hidden State
   ↓
Hidden State 2
   ↓
Time Step 3
Input 6 + Previous Hidden State
   ↓
Hidden State 3
   ↓
Prediction
   ↓
Loss
```

## 3. Backpropagation Through Time

The gradients travel in the opposite direction.

```text
Loss
  ↓
Output Layer
  ↓
Time Step 3
  ↓
Time Step 2
  ↓
Time Step 1
```

The RNN calculates how much each time step contributed to the final error.

## 4. Gradient Calculation

During BPTT, the model calculates gradients for:

- Input-to-hidden weights
- Hidden-to-hidden weights
- Hidden biases
- Output weights
- Output bias

Important:

RNN reuses the same weights at every time step.

Therefore, gradients from different time steps contribute to updating the same shared weights.

For example:

The input-to-hidden weight used at T1 is the same weight used at T2 and T3.

The model combines their gradient contributions.

## 5. Final Gradient Groups

| Parameter | Description |
|---|---|
| Input-to-hidden weights | Connect current inputs to hidden neurons |
| Hidden-to-hidden weights | Carry information between time steps |
| Hidden biases | Biases of hidden neurons |
| Output weights | Connect final hidden state to output |
| Output bias | Bias of output neuron |

---

# RNN — Optimizer and Gradient Descent

## 1. What Does an Optimizer Do?

After BPTT, we have calculated gradients for the weights and biases.

Now we need to update them.

The optimizer uses the gradients to update the parameters.

Main goal:

`Reduce the loss by updating weights and biases.`

## 2. Gradient Descent

We use Gradient Descent.

Formula:

`New Weight = Old Weight - (Learning Rate × Gradient)`

For our example:

`Learning Rate = 0.01`

The same principle applies to all trainable parameters.

## 3. Which Parameters Are Updated?

The optimizer updates:

1. Input-to-hidden weights.
2. Hidden-to-hidden weights.
3. Hidden biases.
4. Output weights.
5. Output bias.

Important:

The same recurrent weights are shared across all time steps.

We do not create separate trainable recurrent weights for T1, T2 and T3.

## 4. What Happens After Updating?

After updating the parameters:

1. Perform forward propagation again.
2. Process the sequence.
3. Calculate a new prediction.
4. Calculate the new loss.
5. Compare the old and new loss.

The goal is to reduce the loss.

---

# RNN — Complete Training Cycle

```text
Input Sequence
      ↓
Time Step 1
      ↓
Hidden State 1
      ↓
Time Step 2
      ↓
Hidden State 2
      ↓
Time Step 3
      ↓
Hidden State 3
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

## Important Differences

| ANN | RNN |
|---|---|
| Processes input features | Processes sequential inputs |
| No recurrent hidden state | Maintains hidden state |
| No time-step recurrence | Reuses weights across time steps |
| Backpropagation | Backpropagation Through Time |
| Suitable for ordinary input-output relationships | Suitable for sequential data |

---

# RNN Training Code — PyTorch

## 1. Import PyTorch

```python
import torch
import torch.nn as nn
```

## 2. Prepare Training Data

```python
X = torch.tensor([
    [[2.0], [4.0], [6.0]]
])

actual_y = torch.tensor([[8.0]])
```

Important:

- 1 sequence
- 3 time steps
- 1 input feature per time step

Input shape:

`[Batch Size, Sequence Length, Input Features]`

`[1, 3, 1]`

## 3. Create RNN Model

Network:

`1 input feature → 2 hidden neurons → 1 output`

```python
class SimpleRNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=2,
            batch_first=True
        )

        self.output = nn.Linear(2, 1)

    def forward(self, x):

        output, hidden = self.rnn(x)

        final_hidden = output[:, -1, :]

        prediction = self.output(final_hidden)

        return prediction
```

## 4. Create Model, Loss Function and Optimizer

```python
model = SimpleRNN()

loss_function = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)
```

- `nn.RNN()` creates the recurrent network.
- `nn.Linear()` creates the output layer.
- `MSELoss()` calculates prediction error.
- `SGD()` updates weights and biases.

## 5. Forward Pass

```python
prediction = model(X)

loss = loss_function(prediction, actual_y)

print("Prediction:", prediction.item())

print("Loss:", loss.item())
```

## 6. Backpropagation Through Time

```python
optimizer.zero_grad()

loss.backward()
```

Important:

`loss.backward()` calculates gradients through the RNN's time steps.

This is Backpropagation Through Time.

No weights are updated yet.

## 7. Optimizer — Update Parameters

```python
optimizer.step()
```

The optimizer updates the RNN's weights and biases using the calculated gradients.

## 8. Calculate New Prediction

```python
new_prediction = model(X)

new_loss = loss_function(new_prediction, actual_y)

print("New Prediction:", new_prediction.item())

print("New Loss:", new_loss.item())
```

---

# RNN — Complete Training Loop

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


# Create RNN model
class SimpleRNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=2,
            batch_first=True
        )

        self.output = nn.Linear(2, 1)

    def forward(self, x):

        output, hidden = self.rnn(x)

        final_hidden = output[:, -1, :]

        prediction = self.output(final_hidden)

        return prediction


# Create model
model = SimpleRNN()

# Loss function
loss_function = nn.MSELoss()

# Optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)


# Training loop
epochs = 100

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

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )


# Final prediction
final_prediction = model(X)

print("Final Predictions:", final_prediction.detach())

print("Actual Values:", actual_y)
```

## Training Sequence

1. `model(X)` performs forward propagation through the sequence.
2. `loss_function(prediction, actual_y)` calculates the loss.
3. `optimizer.zero_grad()` clears old gradients.
4. `loss.backward()` performs Backpropagation Through Time.
5. `optimizer.step()` updates weights and biases.
6. Forward propagation runs again using updated parameters.

---

# Important RNN Concepts

## 1. Hidden State

Hidden state carries information from previous time steps.

## 2. Recurrent Weights

Recurrent weights connect the previous hidden state to the current hidden state.

## 3. Time Steps

Time steps represent the individual positions in a sequence.

## 4. BPTT

Backpropagation Through Time calculates gradients across the sequence by moving backward through time steps.

## 5. Vanishing Gradient

Sometimes gradients become extremely small while travelling backward through many time steps.

This makes it difficult for a basic RNN to learn long-term dependencies.

## 6. Exploding Gradient

Sometimes gradients become extremely large during backpropagation.

This can make training unstable.

## 7. RNN Applications

- Text processing
- Language modelling
- Speech recognition
- Time-series forecasting
- Sequential data analysis
- Stock and cryptocurrency price analysis

**RNN Complete Training Cycle:**

`Sequence Input → Hidden States → Prediction → Loss → BPTT → Optimizer → Updated Parameters`
