# RNN — Dataset, Network, Weights, and Biases

## 1. Dataset

| Row | Previous Value (T1) | Current Value (T2) | Next Value (Y) |
|---:|---:|---:|---:|
| 1 | 1 | 2 | 3 |
| 2 | 2 | 3 | 4 |
| 3 | 3 | 4 | 5 |
| 4 | 4 | 5 | 6 |
| 5 | 5 | 6 | 7 |

- **T1** = First time step
- **T2** = Second time step
- **Y** = Actual output

For Row 1:

- T1 = 1
- T2 = 2
- Y = 3

## 2. RNN model

We use this model:

`1 input feature → 1 hidden neuron → 1 output neuron`

The hidden neuron is reused at every time step.

Time steps:

`T1 → T2`

Hidden states:

`H1, H2`

## 3. Hidden-neuron weight and bias values

| Parameter | Value |
|---|---:|
| Input-to-hidden weight (Wx) | 0.5 |
| Hidden-to-hidden weight (Wh) | 0.5 |
| Hidden bias (Bh) | 0 |

These are the starting values for our example model.

IMPORTANT:

- Wx connects the current input to the hidden neuron.
- Wh connects the previous hidden state to the current hidden state.
- Bh is the hidden bias.

The same Wx, Wh and Bh are reused at T1 and T2.

## 4. Output-neuron weight and bias values

| Connection | Weight |
|---|---:|
| H2 → Output | 2 |

Output bias:

`0`

---

# RNN — Prediction to Error

## 1. Dataset: Row 1

| T1: Previous Value | T2: Current Value | Actual Y: Next Value |
|---:|---:|---:|
| 1 | 2 | 3 |

We use this row to calculate one prediction.

## 2. Hidden-neuron weights and biases

| Parameter | Value |
|---|---:|
| Input-to-hidden weight (Wx) | 0.5 |
| Hidden-to-hidden weight (Wh) | 0.5 |
| Hidden bias (Bh) | 0 |

## 3. Calculate hidden-neuron outputs

For each time step:

`Output = ReLU((Current input × Wx) + (Previous hidden state × Wh) + Bh)`

### H1

At T1:

T1 = 1

Previous hidden state = 0

`ReLU((1 × 0.5) + (0 × 0.5) + 0)`

`= ReLU(0.5 + 0)`

`= 0.5`

### H2

At T2:

T2 = 2

Previous hidden state = H1 = 0.5

`ReLU((2 × 0.5) + (0.5 × 0.5) + 0)`

`= ReLU(1 + 0.25)`

`= 1.25`

Hidden-state outputs:

`[0.5, 1.25]`

Order: [H1, H2]

## 4. Output-neuron weights and bias

| Hidden state | Output weight |
|---|---:|
| H2 | 2 |

Output bias = `0`

## 5. Calculate the prediction

`Prediction = (H2 × 2) + Bias`

Substitute the final hidden state:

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

We use squared error for this one sequence:

`Error = (Prediction - Actual)^2`

`= (2.5 - 3)^2`

`= (-0.5)^2`

`= 0.25`

**Squared error = 0.25**

We have now completed:

`Input sequence → Hidden states → Prediction → Error`

---

# RNN — Backpropagation Through Time (BPTT)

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

dMSE/dPrediction = 2 × (Prediction − Actual Y)

= 2 × (2.5 − 3)

= 2 × (−0.5)

= **−1**

### 🟢 Loss Gradient

**Loss gradient = −1**

---

## 🔴 Step 3: Find Output-Weight Gradient

### 🔵 Forward Propagation

**Output = Final hidden state × Output weight**

### Final Hidden State

**Final hidden state = 1.25**

### Output Weight

**Output weight = 2**

### 🔴 Apply Blame-Assignment Rule

**Output-weight gradient = Loss gradient × Final hidden state**

Loss gradient = −1

−1 × 1.25 = **−1.25**

### 🟢 Final Output-Weight Gradient

**Output-weight gradient = −1.25**

---

## 🔴 Step 4: Backpropagation Through H2

### 🔵 Forward Propagation

**H2 = ReLU((T2 × Wx) + (H1 × Wh) + Bh)**

### H2 — Forward Calculation

T2 = 2

H1 = 0.5

Wx = 0.5

Wh = 0.5

Bh = 0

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

### Find H2 Input-to-Hidden Weight Gradient

**Wx gradient at T2 = Gradient after ReLU × T2**

= −2 × 2

= **−4**

### Find H2 Hidden-to-Hidden Weight Gradient

**Wh gradient at T2 = Gradient after ReLU × H1**

= −2 × 0.5

= **−1**

### Find H2 Bias Gradient

**Bh gradient at T2 = Gradient after ReLU × 1**

= −2 × 1

= **−2**

### 🟢 Final H2 Gradients

**H2 input-to-hidden weight contribution = −4**

**H2 hidden-to-hidden weight contribution = −1**

**H2 bias contribution = −2**

---

## 🔴 Step 5: Backpropagation Through H1

### 🔵 Forward Propagation

**H1 = ReLU((T1 × Wx) + (H0 × Wh) + Bh)**

### H1 — Forward Calculation

T1 = 1

H0 = 0

Wx = 0.5

Wh = 0.5

Bh = 0

**H1 raw value = (T1 × Wx) + (H0 × Wh) + Bh**

= (1 × 0.5) + (0 × 0.5) + 0

= 0.5 + 0

= **0.5**

**H1 final output = ReLU(0.5) = 0.5**

### 🔴 Apply Blame-Assignment Rule

**Gradient reaching H1 = Gradient after H2 × Hidden-to-hidden weight**

= −2 × 0.5

= **−1**

### Differentiate ReLU

H1 raw value = 0.5

ReLU derivative = 1

**Gradient after ReLU = −1 × 1**

= **−1**

### Find H1 Input-to-Hidden Weight Gradient

**Wx gradient at T1 = Gradient after ReLU × T1**

= −1 × 1

= **−1**

### Find H1 Hidden-to-Hidden Weight Gradient

**Wh gradient at T1 = Gradient after ReLU × H0**

= −1 × 0

= **0**

### Find H1 Bias Gradient

**Bh gradient at T1 = Gradient after ReLU × 1**

= −1 × 1

= **−1**

### 🟢 Final H1 Gradients

**H1 input-to-hidden weight contribution = −1**

**H1 hidden-to-hidden weight contribution = 0**

**H1 bias contribution = −1**

---

## 🔴 Step 6: Find Output Bias Gradient

Output bias is added directly to the prediction.

**Output bias gradient = Loss gradient × 1**

= −1 × 1

= **−1**

---

# 🟢 Step 7: Final Gradients

### Input-to-Hidden Weight Gradient

T1 contribution = −1

T2 contribution = −4

**Wx gradient = −1 + (−4)**

= **−5**

### Hidden-to-Hidden Weight Gradient

T1 contribution = 0

T2 contribution = −1

**Wh gradient = 0 + (−1)**

= **−1**

### Hidden Bias Gradient

T1 contribution = −1

T2 contribution = −2

**Bh gradient = −1 + (−2)**

= **−3**

### Output-Weight Gradient

**Output-weight gradient = −1.25**

### Output Bias Gradient

**Output bias gradient = −1**

### 🟢 Final RNN Gradients

| Parameter | Gradient |
|---|---:|
| Wx | −5 |
| Wh | −1 |
| Bh | −3 |
| Wy | −1.25 |
| By | −1 |

---

## 🟢 Backpropagation Complete

We calculated gradients for all 5 trainable parameters:

- 1 input-to-hidden weight
- 1 hidden-to-hidden weight
- 1 hidden bias
- 1 output weight
- 1 output bias

IMPORTANT:

RNN reuses weights and biases across time steps.

Therefore, we add the gradient contributions from T1 and T2.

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

## 🔴 Step 3: Update Input-to-Hidden Weight (Wx)

### Values from Backpropagation

Old weight = 0.5

Gradient = −5

Learning rate = 0.01

### Apply Gradient Descent

**New weight = Old weight − (Learning rate × Gradient)**

= 0.5 − (0.01 × −5)

= 0.5 − (−0.05)

= 0.5 + 0.05

= **0.55**

### 🟢 Updated Input-to-Hidden Weight

Old weight = 0.5

New weight = **0.55**

---

## 🔴 Step 4: Update Hidden-to-Hidden Weight (Wh)

### Values from Backpropagation

Old weight = 0.5

Gradient = −1

Learning rate = 0.01

### Apply Gradient Descent

**New weight = Old weight − (Learning rate × Gradient)**

= 0.5 − (0.01 × −1)

= 0.5 − (−0.01)

= 0.5 + 0.01

= **0.51**

### 🟢 Updated Hidden-to-Hidden Weight

Old weight = 0.5

New weight = **0.51**

---

## 🔴 Step 5: Update Hidden Bias (Bh)

### Values from Backpropagation

Old bias = 0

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

## 🔴 Step 6: Update Output Weight (Wy)

### Values from Backpropagation

Old weight = 2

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

## 🔴 Step 7: Update Output Bias (By)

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

## 🟢 Step 8: Final Updated Parameters

| Parameter | Old Value | New Value |
|---|---:|---:|
| Wx | 0.5 | 0.55 |
| Wh | 0.5 | 0.51 |
| Bh | 0 | 0.03 |
| Wy | 2 | 2.0125 |
| By | 0 | 0.01 |

---

## 🟢 Step 9: What Happens After Updating?

We have updated the weights and biases.

Now we perform forward propagation again using the updated parameters.

### New Forward Propagation

Updated inputs and weights

↓

Calculate H1

↓

Calculate H2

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

## 🔴 Step 10: One Complete Training Cycle

**Forward Propagation**

Input sequence → Hidden states → Output → Prediction

↓

**Calculate Loss**

Prediction − Actual Value

↓

**Backpropagation Through Time**

Calculate gradients for all weights and biases across the time steps.

↓

**Optimizer**

Update all weights and biases using their gradients.

↓

**Forward Propagation Again**

Calculate a new prediction and loss.

---

## 🟢 Important Difference

**Backpropagation Through Time:** Calculates gradients by moving backwards through the time steps.

**Optimizer:** Uses gradients to update weights and biases.

**Gradient Descent:** One optimization method that updates parameters using the learning rate and gradients.

---

## 🟢 Final Result

We have completed one training cycle:

**Prediction → Loss → Backpropagation Through Time → Gradient Descent → Updated Parameters**

The RNN now has updated weights and biases.

Next, we perform forward propagation again to check whether the loss has decreased.

---

# RNN Training Code — Forward Pass, Backpropagation, and Optimizer

## 🔵 1. Import PyTorch

    import torch
    import torch.nn as nn

## 🔵 2. Prepare the training example

    X = torch.tensor([[[1.0], [2.0]]])
    actual_y = torch.tensor([[3.0]])

- Input sequence: `X = [1, 2]`
- Actual output `Y = 3`

## 🔵 3. Create the RNN

Network structure:

`1 input feature → 1 hidden neuron → 1 output neuron`

    class SimpleRNN(nn.Module):

        def __init__(self):
            super().__init__()

            self.rnn = nn.RNN(
                input_size=1,
                hidden_size=1,
                num_layers=1,
                nonlinearity="relu",
                batch_first=True
            )

            self.output = nn.Linear(1, 1)

            # Set the weights and biases from our example
            with torch.no_grad():

                self.rnn.weight_ih_l0.copy_(
                    torch.tensor([[0.5]])
                )

                self.rnn.weight_hh_l0.copy_(
                    torch.tensor([[0.5]])
                )

                self.rnn.bias_ih_l0.zero_()

                self.rnn.bias_hh_l0.zero_()

                self.output.weight.copy_(
                    torch.tensor([[2.0]])
                )

                self.output.bias.zero_()

        def forward(self, x):

            rnn_output, hidden_state = self.rnn(x)

            last_time_step = rnn_output[:, -1, :]

            prediction = self.output(last_time_step)

            return prediction, rnn_output, hidden_state

## 🔵 4. Create the model, loss function, and optimizer

    model = SimpleRNN()

    loss_function = nn.MSELoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01
    )

- `MSELoss()` calculates the error.
- `SGD()` is the optimizer.
- `lr=0.01` is the learning rate.

## 🟢 5. Forward pass

    prediction, rnn_output, hidden_state = model(X)

    loss = loss_function(prediction, actual_y)

    print("All hidden states:", rnn_output.detach())

    print("Final hidden state:", hidden_state.detach())

    print("Prediction:", prediction.item())

    print("Loss:", loss.item())

Expected values:

    H1 = 0.5
    H2 = 1.25

    Prediction = 2.5

    Loss = 0.25

## 🟠 6. Backpropagation — calculate gradients

    optimizer.zero_grad()

    loss.backward()

- `zero_grad()` clears old gradients.
- `backward()` calculates gradients for the weights and biases.
- PyTorch automatically performs Backpropagation Through Time (BPTT).
- **No weights are updated yet.**

Display the gradients:

    print("Input-to-hidden weight gradient:")
    print(model.rnn.weight_ih_l0.grad)

    print("Hidden-to-hidden weight gradient:")
    print(model.rnn.weight_hh_l0.grad)

    print("First RNN bias gradient:")
    print(model.rnn.bias_ih_l0.grad)

    print("Second RNN bias gradient:")
    print(model.rnn.bias_hh_l0.grad)

    print("Output weight gradient:")
    print(model.output.weight.grad)

    print("Output bias gradient:")
    print(model.output.bias.grad)

## 🟢 7. Optimizer — update weights and biases

    optimizer.step()

`step()` updates the model parameters using the gradients calculated by `backward()`.

Display the updated parameters:

    print("Updated input-to-hidden weight:")
    print(model.rnn.weight_ih_l0.detach())

    print("Updated hidden-to-hidden weight:")
    print(model.rnn.weight_hh_l0.detach())

    print("Updated RNN biases:")
    print(model.rnn.bias_ih_l0.detach())
    print(model.rnn.bias_hh_l0.detach())

    print("Updated output weight:")
    print(model.output.weight.detach())

    print("Updated output bias:")
    print(model.output.bias.detach())

## 🔵 8. Calculate the new prediction and loss

    new_prediction, _, _ = model(X)

    new_loss = loss_function(new_prediction, actual_y)

    print("Prediction after update:", new_prediction.item())

    print("Loss after update:", new_loss.item())

## 🔴 9. The complete training sequence

    # 1. Forward pass
    prediction, rnn_output, hidden_state = model(X)

    # 2. Calculate loss
    loss = loss_function(prediction, actual_y)

    # 3. Clear old gradients
    optimizer.zero_grad()

    # 4. Backpropagation Through Time
    loss.backward()

    # 5. Optimizer: update weights and biases
    optimizer.step()

**Remember:**

    Forward pass  → Calculate hidden states and prediction
    Loss          → Calculate prediction error
    backward()    → Calculate gradients through time
    step()        → Update weights and biases

## 🔵 10. Complete RNN training loop

    epochs = 100

    for epoch in range(epochs):

        # Forward pass
        prediction, rnn_output, hidden_state = model(X)

        # Calculate loss
        loss = loss_function(prediction, actual_y)

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation Through Time
        loss.backward()

        # Update weights and biases
        optimizer.step()

        # Display training progress
        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch [{epoch + 1}/{epochs}], "
                f"Prediction: {prediction.item():.4f}, "
                f"Loss: {loss.item():.4f}"
            )

## Training sequence

1. `model(X)` performs the forward pass and calculates the prediction.
2. `loss_function(prediction, actual_y)` calculates the loss.
3. `optimizer.zero_grad()` clears old gradients.
4. `loss.backward()` calculates gradients through BPTT.
5. `optimizer.step()` updates the weights and biases.
6. Run the forward pass again to calculate the new prediction and loss.
