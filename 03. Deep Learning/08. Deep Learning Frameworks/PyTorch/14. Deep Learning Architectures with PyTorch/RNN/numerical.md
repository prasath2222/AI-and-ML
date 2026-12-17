# RNN — Dataset, Network, Weights, and Biases

## 1. Dataset

We will use a simple dataset containing sequences.

| Row | Time Step 1 (T1) | Time Step 2 (T2) | Actual Output (Y) |
|---:|---:|---:|---:|
| 1 | 1 | 2 | 3 |
| 2 | 2 | 3 | 4 |
| 3 | 3 | 4 | 5 |
| 4 | 4 | 5 | 6 |
| 5 | 5 | 6 | 7 |

- **T1** = First input in the sequence.
- **T2** = Second input in the sequence.
- **Y** = Actual output we want the model to predict.

For Row 1:

- T1 = 1
- T2 = 2
- Y = 3

**Important:** In an RNN, the inputs are given in sequence, one time step after another.

## 2. RNN model

We use this model:

`1 input feature → 1 hidden neuron → 1 output neuron`

The same hidden neuron processes both time steps.

```text
             Time Step 1
                  |
                  v
             Hidden H1
                  |
                  | Previous hidden state
                  v
             Hidden H2
                  |
                  v
                Output
```

- H1 = Hidden state at Time Step 1.
- H2 = Hidden state at Time Step 2.

Unlike a normal feedforward ANN, the RNN passes the previous hidden state into the next time step.

## 3. Hidden-neuron weight and bias values

An RNN has two important hidden-layer weights:

| Weight | Value | Purpose |
|---|---:|---|
| Input weight (Wx) | 0.5 | Connects the input to the hidden neuron |
| Recurrent weight (Wh) | 0.5 | Connects the previous hidden state to the next hidden state |

Hidden bias:

`Bh = 0`

These are the starting values for our example model.

### Initial hidden state

`H0 = 0`

The initial hidden state is zero because this is where our sequence starts.

## 4. Output-neuron weight and bias values

| Connection | Weight |
|---|---:|
| Hidden state → Output | 2 |

Output bias:

`By = 0`

These are the starting values for our example model.

---

# RNN — Prediction to Error

## 1. Dataset: Row 1

| Time Step 1 | Time Step 2 | Actual Y |
|---:|---:|---:|
| 1 | 2 | 3 |

We use this row to calculate one prediction.

## 2. Hidden-neuron weights and biases

| Parameter | Value |
|---|---:|
| Input weight (Wx) | 0.5 |
| Recurrent weight (Wh) | 0.5 |
| Hidden bias (Bh) | 0 |

Initial hidden state:

`H0 = 0`

Output weight:

`Wy = 2`

Output bias:

`By = 0`

## 3. Calculate the hidden-state outputs

For each time step:

`Hidden state = ReLU((Current input × Wx) + (Previous hidden state × Wh) + Bh)`

### 🔵 Time Step 1 — Calculate H1

Values:

- Current input = 1
- Previous hidden state = H0 = 0
- Wx = 0.5
- Wh = 0.5
- Bh = 0

Apply the formula:

`H1 = ReLU((T1 × Wx) + (H0 × Wh) + Bh)`

`= ReLU((1 × 0.5) + (0 × 0.5) + 0)`

`= ReLU(0.5 + 0)`

`= 0.5`

**H1 = 0.5**

### 🔵 Time Step 2 — Calculate H2

Values:

- Current input = 2
- Previous hidden state = H1 = 0.5
- Wx = 0.5
- Wh = 0.5
- Bh = 0

Apply the formula:

`H2 = ReLU((T2 × Wx) + (H1 × Wh) + Bh)`

`= ReLU((2 × 0.5) + (0.5 × 0.5) + 0)`

`= ReLU(1 + 0.25)`

`= 1.25`

**H2 = 1.25**

### Final hidden-state outputs

`[H1, H2]`

`= [0.5, 1.25]`

## 4. Output-neuron weight and bias

| Connection | Weight |
|---|---:|
| H2 → Output | 2 |

Output bias = `0`

We use the final hidden state H2 to calculate the prediction.

## 5. Calculate the prediction

`Prediction = (Final hidden state × Output weight) + Output bias`

Substitute the values:

`= (1.25 × 2) + 0`

`= 2.5`

**Predicted Y = 2.5**

## 6. Compare prediction with the actual value

| Value | Score |
|---|---:|
| Prediction | 2.5 |
| Actual Y | 3 |

`Difference = Prediction - Actual`

`= 2.5 - 3`

`= -0.5`

The prediction is **0.5 below** the actual value.

## 7. Calculate squared error

We use squared error for this one row:

`Error = (Prediction - Actual)^2`

`= (2.5 - 3)^2`

`= (-0.5)^2`

`= 0.25`

**Squared error = 0.25**

We have now completed:

`Sequence → Hidden states → Prediction → Error`

---

# RNN — Backpropagation

## 🔴 Step 1: Calculate MSE Loss

### Forward Propagation Values

Prediction = 2.5

Actual Y = 3

### Calculate MSE

MSE = (Prediction − Actual Y)²

= (2.5 − 3)²

= (−0.5)²

= **0.25**

---

## 🔴 Step 2: Differentiate MSE

### Apply Differential

`dMSE/dPrediction = 2 × (Prediction − Actual Y)`

`= 2 × (2.5 − 3)`

`= 2 × (−0.5)`

`= −1`

### 🟢 Loss Gradient

**Loss gradient = −1**

---

## 🔴 Step 3: Find Output-Weight Gradient

### 🔵 Forward Propagation

`Output = Final hidden state × Output weight + Output bias`

### Final Hidden State

**Final hidden state = 1.25**

### Output Weight

**Output weight = 2**

### 🔴 Apply Blame-Assignment Rule

`Output-weight gradient = Loss gradient × Final hidden state`

`= −1 × 1.25`

`= −1.25`

### 🟢 Final Output-Weight Gradient

**Output-weight gradient = −1.25**

---

## 🔴 Step 4: Backpropagation Through H2

### 🔵 Forward Propagation

**H2 = ReLU((T2 × Wx) + (H1 × Wh) + Bh)**

### H2 — Forward Calculation

T2 = 2

H1 = 0.5

Wx = 0.5  |  Wh = 0.5  |  Bh = 0

**H2 raw value = (T2 × Wx) + (H1 × Wh) + Bh**

= (2 × 0.5) + (0.5 × 0.5) + 0

= 1 + 0.25

= **1.25**

**H2 final output = ReLU(1.25) = 1.25**

### 🔴 Apply Blame-Assignment Rule

**Gradient reaching H2 = Loss gradient × Output weight**

= −1 × 2

= **−2**

### Differentiate ReLU

H2 raw value = 1.25

ReLU derivative = 1

**Gradient after ReLU = −2 × 1**

= **−2**

### Find H2 Weight Gradients

**Wx gradient from H2 = Gradient after ReLU × T2**

= −2 × 2

= **−4**

**Wh gradient from H2 = Gradient after ReLU × H1**

= −2 × 0.5

= **−1**

**Bh gradient from H2 = Gradient after ReLU × 1**

= −2 × 1

= **−2**

### 🟢 Final H2 Gradients

**H2 input-weight gradient = −4**

**H2 recurrent-weight gradient = −1**

**H2 bias gradient = −2**

---

## 🔴 Step 5: Backpropagation Through H1

### 🔵 Forward Propagation

**H1 = ReLU((T1 × Wx) + (H0 × Wh) + Bh)**

### H1 — Forward Calculation

T1 = 1

H0 = 0

Wx = 0.5  |  Wh = 0.5  |  Bh = 0

**H1 raw value = (T1 × Wx) + (H0 × Wh) + Bh**

= (1 × 0.5) + (0 × 0.5) + 0

= 0.5 + 0

= **0.5**

**H1 final output = ReLU(0.5) = 0.5**

### 🔴 Apply Blame-Assignment Rule

The gradient from H2 travels backwards through the recurrent connection to H1.

**Gradient reaching H1 = Gradient reaching H2 × Recurrent weight**

= −2 × 0.5

= **−1**

### Differentiate ReLU

H1 raw value = 0.5

ReLU derivative = 1

**Gradient after ReLU = −1 × 1**

= **−1**

### Find H1 Weight Gradients

**Wx gradient from H1 = Gradient after ReLU × T1**

= −1 × 1

= **−1**

**Wh gradient from H1 = Gradient after ReLU × H0**

= −1 × 0

= **0**

**Bh gradient from H1 = Gradient after ReLU × 1**

= −1 × 1

= **−1**

### 🟢 Final H1 Gradients

**H1 input-weight gradient = −1**

**H1 recurrent-weight gradient = 0**

**H1 bias gradient = −1**

---

## 🔴 Step 6: Combine the Gradients

An important difference in RNN backpropagation:

The same weights are reused at every time step.

Therefore, we add the gradients from both time steps.

### Input-Weight Gradient

From H1:

`−1`

From H2:

`−4`

Total:

`Wx gradient = −1 + (−4)`

`= −5`

### Recurrent-Weight Gradient

From H1:

`0`

From H2:

`−1`

Total:

`Wh gradient = 0 + (−1)`

`= −1`

### Hidden-Bias Gradient

From H1:

`−1`

From H2:

`−2`

Total:

`Bh gradient = −1 + (−2)`

`= −3`

---

## 🔴 Step 7: Find Output Bias Gradient

Output bias is added directly to the prediction.

**Output bias gradient = Loss gradient × 1**

= −1 × 1

= **−1**

---

## 🟢 Step 8: Final Gradients

### Hidden-Layer Gradients

**Input-weight gradient**

`Wx = −5`

**Recurrent-weight gradient**

`Wh = −1`

**Hidden-bias gradient**

`Bh = −3`

### Output-Layer Gradients

**Output-weight gradient**

`Wy = −1.25`

**Output-bias gradient**

`By = −1`

### 🟢 Backpropagation Complete

We calculated gradients for all 5 trainable parameters:

- 1 input weight (Wx)
- 1 recurrent weight (Wh)
- 1 hidden bias (Bh)
- 1 output weight (Wy)
- 1 output bias (By)

Next: Update the weights and biases using Gradient Descent.

---

# RNN — Optimizer and Gradient Descent

## 🔴 Step 1: What Does an Optimizer Do?

We have completed backpropagation.

We calculated the gradients for all weights and biases.

Now we need to use those gradients to update the weights and biases.

**Main goal: Reduce the loss by updating the model's weights and biases.**

The optimizer uses the gradients calculated during backpropagation to decide how to update the parameters.

---

## 🔴 Step 2: Gradient Descent

We will use Gradient Descent as our optimizer.

### Main Formula

**New weight = Old weight − (Learning rate × Gradient)**

Where:

- Old weight = Current weight before updating
- Learning rate = Controls the size of the update
- Gradient = The gradient calculated during backpropagation

### Learning Rate

For our example:

**Learning rate = 0.01**

This means we multiply each gradient by 0.01 before updating its parameter.

---

## 🔴 Step 3: Update the Output Weight

### Values from Backpropagation

Old output weight = 2

Gradient = −1.25

Learning rate = 0.01

### Apply Gradient Descent

**New weight = Old weight − (Learning rate × Gradient)**

= 2 − (0.01 × −1.25)

= 2 − (−0.0125)

= 2 + 0.0125

= **2.0125**

### 🟢 Updated Output Weight

Old weight = 2

New weight = **2.0125**

---

## 🔴 Step 4: Update the Input Weight

### Values from Backpropagation

Old input weight = 0.5

Gradient = −5

Learning rate = 0.01

### Apply Gradient Descent

**New weight = Old weight − (Learning rate × Gradient)**

= 0.5 − (0.01 × −5)

= 0.5 − (−0.05)

= 0.5 + 0.05

= **0.55**

### 🟢 Updated Input Weight

Old weight = 0.5

New weight = **0.55**

---

## 🔴 Step 5: Update the Recurrent Weight

### Values from Backpropagation

Old recurrent weight = 0.5

Gradient = −1

Learning rate = 0.01

### Apply Gradient Descent

**New weight = Old weight − (Learning rate × Gradient)**

= 0.5 − (0.01 × −1)

= 0.5 − (−0.01)

= 0.5 + 0.01

= **0.51**

### 🟢 Updated Recurrent Weight

Old weight = 0.5

New weight = **0.51**

---

## 🔴 Step 6: Update the Hidden Bias

### Values from Backpropagation

Old hidden bias = 0

Bias gradient = −3

Learning rate = 0.01

### Apply Gradient Descent

**New bias = Old bias − (Learning rate × Bias gradient)**

= 0 − (0.01 × −3)

= 0 − (−0.03)

= 0 + 0.03

= **0.03**

### 🟢 Updated Hidden Bias

Old bias = 0

New bias = **0.03**

---

## 🔴 Step 7: Update the Output Bias

### Values

Old output bias = 0

Output bias gradient = −1

Learning rate = 0.01

### Apply Gradient Descent

**New output bias = Old output bias − (Learning rate × Gradient)**

= 0 − (0.01 × −1)

= 0 − (−0.01)

= 0 + 0.01

= **0.01**

---

## 🟢 Step 8: What Happens After Updating?

We have updated the weights and biases.

| Parameter | Old Value | New Value |
|---|---:|---:|
| Input weight (Wx) | 0.5 | 0.55 |
| Recurrent weight (Wh) | 0.5 | 0.51 |
| Hidden bias (Bh) | 0 | 0.03 |
| Output weight (Wy) | 2 | 2.0125 |
| Output bias (By) | 0 | 0.01 |

Now we perform forward propagation again using the updated parameters.

### New Forward Propagation

Updated inputs and weights

↓

Calculate hidden state at T1

↓

Calculate hidden state at T2

↓

Calculate the new prediction

↓

Calculate the new loss

### Compare the Loss

Old loss = 0.25

New loss = Recalculate using the updated weights and biases.

The goal is for the new loss to become smaller.

If the loss decreases, the update helped the model.

If the loss increases, the update may have been too large or moved in an unhelpful direction.

---

## 🔴 Step 9: One Complete Training Cycle

**Forward Propagation**

Sequence → Hidden States → Output → Prediction

↓

**Calculate Loss**

Prediction − Actual Value

↓

**Backpropagation Through Time (BPTT)**

Calculate gradients backwards through the time steps.

↓

**Combine Gradients**

Add the gradients for weights reused across time steps.

↓

**Optimizer**

Update all weights and biases using their gradients.

↓

**Forward Propagation Again**

Calculate a new prediction and loss.

---

## 🟢 Important Difference

**Forward propagation:** Processes the input sequence and calculates the prediction.

**Backpropagation Through Time (BPTT):** Calculates gradients by moving backwards through the time steps.

**Optimizer:** Uses gradients to update weights and biases.

**Gradient Descent:** One optimization method that updates parameters using the learning rate and gradients.

---

## 🟢 Final Result

We have completed one RNN training cycle:

**Sequence → Prediction → Loss → BPTT → Gradient Descent → Updated Parameters**

The RNN now has updated weights and biases.

Next, we perform forward propagation again to check whether the loss has decreased.

---

# RNN Training Code — Forward Pass, Backpropagation, and Optimizer

We use the same example:

- Input sequence: `T1 = 1, T2 = 2`
- Actual output: `Y = 3`
- Network: `1 input feature → 1 hidden neuron → 1 output`
- Learning rate: `0.01`

We will train the model using all five rows in our dataset.

## 🔵 1. Import PyTorch

## 🔵 2. Prepare the training data

Our input data contains five sequences.

Each sequence has:

- Two time steps.
- One input feature at each time step.

## 🔵 3. Create the RNN

Network structure:

```text
1 input feature → 1 hidden neuron → 1 output neuron
```

The RNN processes the sequence and returns hidden states for both time steps.

We use the final hidden state to calculate the prediction.

## 🔵 4. Create the model, loss function, and optimizer

- `nn.RNN()` creates the recurrent neural network.
- `nn.Linear()` creates the output layer.
- `MSELoss()` calculates the error.
- `SGD()` is the optimizer.
- `lr=0.01` is the learning rate.

**Important:** PyTorch's `nn.RNN` has two internal bias parameters. We freeze one so that the example uses one effective hidden bias, matching our manual calculations.

## 🟢 5. Forward pass

The model processes both time steps.

It calculates:

- H1 = First hidden state.
- H2 = Second hidden state.
- Prediction = Output calculated using H2.

## 🟠 6. Backpropagation — calculate gradients

`zero_grad()` clears old gradients.

`backward()` calculates gradients through the RNN, including the previous time steps.

**No weights are updated yet.**

## 🟢 7. Optimizer — update weights and biases

`step()` updates the model parameters using the gradients calculated by `backward()`.

## 🔵 8. Calculate the new prediction and loss

After updating the parameters, we perform forward propagation again.

We calculate the new prediction and loss.

## 🔴 9. The complete training sequence

```text
Forward pass  → Calculate prediction
Loss          → Calculate prediction error
backward()    → Calculate gradients through time
step()        → Update weights and biases
```

## 🔵 10. Complete RNN training loop

```python
import torch
import torch.nn as nn

# Training data
# Shape: (5 sequences, 2 time steps, 1 feature)

X = torch.tensor([
    [[1.0], [2.0]],
    [[2.0], [3.0]],
    [[3.0], [4.0]],
    [[4.0], [5.0]],
    [[5.0], [6.0]]
])

actual_y = torch.tensor([
    [3.0],
    [4.0],
    [5.0],
    [6.0],
    [7.0]
])


# Create RNN model
# 1 input feature -> 1 hidden neuron -> 1 output

class SimpleRNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Create RNN layer
        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=1,
            num_layers=1,
            nonlinearity="relu",
            batch_first=True
        )

        # Create output layer
        self.output = nn.Linear(1, 1)

        # Freeze the second internal RNN bias
        # This keeps one effective hidden bias
        self.rnn.bias_hh_l0.requires_grad_(False)

        # Set starting weights and biases
        with torch.no_grad():

            self.rnn.weight_ih_l0.fill_(0.5)

            self.rnn.weight_hh_l0.fill_(0.5)

            self.rnn.bias_ih_l0.fill_(0.0)

            self.rnn.bias_hh_l0.fill_(0.0)

            self.output.weight.fill_(2.0)

            self.output.bias.fill_(0.0)

    # Define forward pass
    def forward(self, x):

        # Process the complete sequence
        rnn_output, hidden_state = self.rnn(x)

        # Get the final time-step hidden output
        last_time_step = rnn_output[:, -1, :]

        # Calculate prediction
        prediction = self.output(last_time_step)

        return prediction, rnn_output, hidden_state


# Create model
model = SimpleRNN()


# Create loss function
loss_function = nn.MSELoss()


# Create optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)


# Initial forward pass
prediction, hidden_outputs, hidden_state = model(X)

# Calculate initial loss
loss = loss_function(prediction, actual_y)

print("Initial hidden outputs:")
print(hidden_outputs.detach())

print("Initial predictions:")
print(prediction.detach())

print("Initial loss:")
print(loss.item())


# Backpropagation
optimizer.zero_grad()

loss.backward()


# Display gradients
print("Input weight gradient:")
print(model.rnn.weight_ih_l0.grad)

print("Recurrent weight gradient:")
print(model.rnn.weight_hh_l0.grad)

print("Hidden bias gradient:")
print(model.rnn.bias_ih_l0.grad)

print("Output weight gradient:")
print(model.output.weight.grad)

print("Output bias gradient:")
print(model.output.bias.grad)


# Optimizer updates weights and biases
optimizer.step()


# Calculate prediction after one update
new_prediction, _, _ = model(X)

new_loss = loss_function(new_prediction, actual_y)

print("Prediction after update:")
print(new_prediction.detach())

print("Loss after update:")
print(new_loss.item())


# Training loop
epochs = 100

for epoch in range(epochs):

    # Forward pass
    prediction, _, _ = model(X)

    # Calculate loss
    loss = loss_function(prediction, actual_y)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation through time
    loss.backward()

    # Update weights and biases
    optimizer.step()

    # Display training progress
    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )


# Final prediction
final_prediction, _, _ = model(X)

print("Final predictions:")
print(final_prediction.detach())

print("Actual outputs:")
print(actual_y)
```

## Training sequence

1. `model(X)` performs the forward pass and calculates hidden states and predictions.
2. `loss_function(prediction, actual_y)` calculates the loss.
3. `optimizer.zero_grad()` clears old gradients.
4. `loss.backward()` calculates gradients through time.
5. `optimizer.step()` updates the weights and biases.
6. Run the forward pass again to calculate the new prediction and loss.

**One important distinction:** Our manual calculations used only Row 1, while the complete training code calculates gradients using all five rows. Therefore, the gradients from the full training loop will not be identical to the manual Row 1 gradients.
