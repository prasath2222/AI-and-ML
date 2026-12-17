# RNN — Dataset, Network, Weights, and Biases

## 1. Dataset

RNN is used when data has a sequence or time order.

Example: Predicting the next value using previous values.

| Row | T1 (Input 1) | T2 (Input 2) | Actual Y (Output) |
|---|---:|---:|---:|
| 1 | 1 | 2 | 3 |
| 2 | 2 | 3 | 4 |
| 3 | 3 | 4 | 5 |
| 4 | 4 | 5 | 6 |

Here:
- T1 = First time step
- T2 = Second time step
- Y = Actual output

For Row 1:
- T1 = 1
- T2 = 2
- Actual Y = 3

IMPORTANT:

In ANN, we give all input features to the network together.

In RNN, we give sequential inputs one time step at a time.

For example:

T1 → T2 → Prediction

---

## 2. RNN Network Architecture

Our example network:

1 input feature → 1 hidden neuron → 1 output neuron

The RNN processes the sequence one time step at a time.

T1 = 1
    ↓
RNN Cell
    ↓
Hidden State H1
    ↓
T2 = 2 + Previous Hidden State H1
    ↓
RNN Cell
    ↓
Hidden State H2
    ↓
Output Neuron
    ↓
Prediction

IMPORTANT:

The RNN cell remembers the previous hidden state.

At T1, it creates H1.

At T2, it takes H1 and the new input to create H2.

Finally, H2 is passed to the output neuron.

---

## 3. Understanding RNN Weights and Biases

RNN has three important weight groups:

1. Input-to-hidden weight (Wx)
2. Hidden-to-hidden weight (Wh)
3. Hidden-to-output weight (Wy)

We also have:

- Hidden bias (Bh)
- Output bias (By)

For our example, assume these starting values:

| Parameter | Value |
|---|---:|
| Input-to-hidden weight (Wx) | 0.5 |
| Hidden-to-hidden weight (Wh) | 0.5 |
| Hidden bias (Bh) | 0 |
| Hidden-to-output weight (Wy) | 2 |
| Output bias (By) | 0 |

IMPORTANT:

ANN has weights connecting the input and hidden layers.

RNN has an additional hidden-to-hidden weight because it passes information from the previous time step to the next time step.

The same Wx, Wh and Bh are reused at every time step.

They are not different weights for T1 and T2.

---

# RNN — Prediction to Error

## 1. Select One Row

We take Row 1 from our dataset.

| T1 | T2 | Actual Y |
|---:|---:|---:|
| 1 | 2 | 3 |

Starting values:

| Parameter | Value |
|---|---:|
| Wx | 0.5 |
| Wh | 0.5 |
| Bh | 0 |
| Wy | 2 |
| By | 0 |

We use ReLU activation.

## 2. Calculate First Hidden State (H1)

At the first time step:

Input = 1

Previous hidden state = 0

Why is the previous hidden state 0?

Because this is the first time step. There is no previous information.

Formula:

H1 = ReLU((Input × Wx) + (Previous Hidden State × Wh) + Bh)

Substitute:

H1 = ReLU((1 × 0.5) + (0 × 0.5) + 0)

H1 = ReLU(0.5)

H1 = 0.5

H1 = 0.5

## 3. Calculate Second Hidden State (H2)

At the second time step:

Input = 2

Previous hidden state = H1 = 0.5

Formula:

H2 = ReLU((Input × Wx) + (Previous Hidden State × Wh) + Bh)

Substitute:

H2 = ReLU((2 × 0.5) + (0.5 × 0.5) + 0)

H2 = ReLU(1 + 0.25)

H2 = ReLU(1.25)

H2 = 1.25

H2 = 1.25

IMPORTANT:

Notice that H2 uses two things:

1. Current input = 2
2. Previous hidden state = 0.5

This is how RNN carries information from the previous time step.

## 4. Calculate Prediction

Now we pass the final hidden state H2 to the output neuron.

Formula:

Prediction = (H2 × Wy) + By

Substitute:

Prediction = (1.25 × 2) + 0

Prediction = 2.5

Predicted Y = 2.5

## 5. Compare Prediction with Actual Value

| Value | Score |
|---|---:|
| Prediction | 2.5 |
| Actual Y | 3 |

Difference:

Prediction - Actual

= 2.5 - 3

= -0.5

Our prediction is 0.5 below the actual value.

## 6. Calculate Error

We use Mean Squared Error (MSE).

Error = (Prediction - Actual)^2

= (2.5 - 3)^2

= (-0.5)^2

= 0.25

Squared Error = 0.25

We have completed:

Input Sequence → Hidden States → Prediction → Error

---

# RNN — Backpropagation Through Time (BPTT)

## 1. What is BPTT?

In ANN, backpropagation sends the error backwards through the network.

In RNN, the error travels backwards through the time steps.

This is called:

Backpropagation Through Time (BPTT).

Our forward sequence was:

T1 → H1 → T2 → H2 → Prediction → Error

During backpropagation, the error travels backwards:

Error → Prediction → H2 → H1

IMPORTANT:

RNN does not just calculate gradients for the final time step.

It also sends gradients backwards to earlier time steps because earlier hidden states contributed to the final prediction.

## 2. Calculate MSE Loss

Prediction = 2.5

Actual Y = 3

MSE = (Prediction - Actual)^2

= (2.5 - 3)^2

= (-0.5)^2

= 0.25

MSE Loss = 0.25

## 3. Calculate Loss Gradient

We differentiate the MSE with respect to the prediction.

Formula:

dLoss/dPrediction = 2 × (Prediction - Actual)

Substitute:

= 2 × (2.5 - 3)

= 2 × (-0.5)

= -1

Loss gradient = -1

## 4. Calculate Output Weight Gradient (Wy)

Output formula:

Prediction = H2 × Wy + By

Output weight gradient:

dLoss/dWy = Loss gradient × H2

= -1 × 1.25

= -1.25

Wy gradient = -1.25

## 5. Calculate Output Bias Gradient (By)

Output bias gradient:

dLoss/dBy = Loss gradient × 1

= -1 × 1

= -1

By gradient = -1

## 6. Send Gradient Back to H2

We need to send the gradient from the output neuron back to H2.

Formula:

Gradient reaching H2 = Loss gradient × Wy

= -1 × 2

= -2

H2 = 1.25

Because we used ReLU, its derivative is 1 for a positive value.

Gradient after ReLU:

= -2 × 1

= -2

Gradient reaching H2 = -2

## 7. Calculate Wx Gradient at T2

At T2:

Input = 2

Gradient reaching H2 = -2

Formula:

Wx gradient at T2 = Gradient reaching H2 × Input

= -2 × 2

= -4

T2 contribution to Wx gradient = -4

## 8. Calculate Wh Gradient at T2

At T2, the previous hidden state is H1 = 0.5.

Formula:

Wh gradient at T2 = Gradient reaching H2 × H1

= -2 × 0.5

= -1

T2 contribution to Wh gradient = -1

## 9. Calculate Hidden Bias Gradient at T2

Formula:

Bh gradient at T2 = Gradient reaching H2 × 1

= -2 × 1

= -2

T2 contribution to Bh gradient = -2

## 10. Send Gradient Back to H1

Now we send the gradient from H2 backwards to H1.

Why?

Because H2 was calculated using H1.

Formula:

Gradient reaching H1 = Gradient reaching H2 × Wh

= -2 × 0.5

= -1

H1 = 0.5

Because H1 is positive, ReLU derivative = 1.

Gradient after ReLU:

= -1 × 1

= -1

Gradient reaching H1 = -1

## 11. Calculate Wx Gradient at T1

At T1:

Input = 1

Gradient reaching H1 = -1

Formula:

Wx gradient at T1 = Gradient reaching H1 × Input

= -1 × 1

= -1

T1 contribution to Wx gradient = -1

## 12. Calculate Wh Gradient at T1

At T1, the previous hidden state is H0 = 0.

Formula:

Wh gradient at T1 = Gradient reaching H1 × H0

= -1 × 0

= 0

T1 contribution to Wh gradient = 0

## 13. Calculate Hidden Bias Gradient at T1

Formula:

Bh gradient at T1 = Gradient reaching H1 × 1

= -1 × 1

= -1

T1 contribution to Bh gradient = -1

## 14. Calculate Final Gradients

IMPORTANT:

The same weights are reused at T1 and T2.

Therefore, we add the gradient contributions from both time steps.

### Input-to-hidden weight (Wx)

T1 contribution = -1

T2 contribution = -4

Total:

Wx gradient = -1 + (-4)

Wx gradient = -5

### Hidden-to-hidden weight (Wh)

T1 contribution = 0

T2 contribution = -1

Total:

Wh gradient = 0 + (-1)

Wh gradient = -1

### Hidden bias (Bh)

T1 contribution = -1

T2 contribution = -2

Total:

Bh gradient = -1 + (-2)

Bh gradient = -3

### Output weight (Wy)

Wy gradient = -1.25

### Output bias (By)

By gradient = -1

Final gradient table:

| Parameter | Gradient |
|---|---:|
| Wx | -5 |
| Wh | -1 |
| Bh | -3 |
| Wy | -1.25 |
| By | -1 |

---

# RNN — Optimizer and Gradient Descent

## 1. What is an Optimizer?

After calculating gradients, we need to update the weights and biases.

The optimizer does this.

We use Gradient Descent.

Formula:

New Weight = Old Weight - (Learning Rate × Gradient)

Assume:

Learning Rate = 0.01

## 2. Update Wx

Old Wx = 0.5

Gradient = -5

New Wx = Old Wx - (Learning Rate × Gradient)

= 0.5 - (0.01 × -5)

= 0.5 + 0.05

New Wx = 0.55

## 3. Update Wh

Old Wh = 0.5

Gradient = -1

New Wh = 0.5 - (0.01 × -1)

= 0.5 + 0.01

New Wh = 0.51

## 4. Update Bh

Old Bh = 0

Gradient = -3

New Bh = 0 - (0.01 × -3)

= 0.03

New Bh = 0.03

## 5. Update Wy

Old Wy = 2

Gradient = -1.25

New Wy = 2 - (0.01 × -1.25)

= 2 + 0.0125

New Wy = 2.0125

## 6. Update By

Old By = 0

Gradient = -1

New By = 0 - (0.01 × -1)

= 0.01

New By = 0.01

## 7. Final Updated Parameters

| Parameter | Old Value | New Value |
|---|---:|---:|
| Wx | 0.5 | 0.55 |
| Wh | 0.5 | 0.51 |
| Bh | 0 | 0.03 |
| Wy | 2 | 2.0125 |
| By | 0 | 0.01 |

The optimizer updates all trainable parameters using their gradients.

IMPORTANT:

This is one training step for one sequence.

In actual training, the model repeats this process across many sequences and many epochs.

---

# RNN — Understanding the Dataset Shape

## 1. How Does RNN Receive Data?

Our dataset has:

- 4 sequences
- 2 time steps in each sequence
- 1 feature at each time step

So the input shape is:

(4, 2, 1)

Meaning:

| Dimension | Meaning | Value |
|---|---|---:|
| First | Number of sequences (batch size) | 4 |
| Second | Time steps (sequence length) | 2 |
| Third | Features at each time step | 1 |

IMPORTANT:

Batch size = Number of sequences.

Sequence length = Number of time steps inside each sequence.

Input size = Number of features at each time step.

For our dataset:

4 sequences × 2 time steps × 1 feature

Input shape = (4, 2, 1)

## 2. What Does input_size Mean?

In PyTorch:

nn.RNN(input_size=1, hidden_size=8)

input_size = 1 means:

At each time step, we provide one input feature.

It does not mean we have only one row.

It does not mean we have only one sequence.

It means each time step contains one feature.

## 3. What Does hidden_size Mean?

hidden_size = 8 means:

The RNN has 8 hidden neurons.

Each time step produces 8 hidden values.

For example:

Input at T1 → 8 hidden values

Input at T2 → 8 hidden values

The hidden state carries information from one time step to the next.

## 4. What Does num_layers Mean?

num_layers = 1 means:

We have one RNN layer.

num_layers = 2 means:

We stack two RNN layers.

This is different from the number of time steps.

---

# RNN — PyTorch Implementation

## 1. Import Libraries

import torch
import torch.nn as nn
import torch.optim as optim

## 2. Create Dataset

X = torch.tensor([
    [[1.0], [2.0]],
    [[2.0], [3.0]],
    [[3.0], [4.0]],
    [[4.0], [5.0]]
])

Y = torch.tensor([
    [3.0],
    [4.0],
    [5.0],
    [6.0]
])

## 3. Understand the Input Shape

print(X.shape)

Output:

torch.Size([4, 2, 1])

Explanation:

4 = Number of sequences

2 = Number of time steps

1 = Number of features at each time step

## 4. Create RNN Model

class SimpleRNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=8,
            num_layers=1,
            batch_first=True
        )

        self.output = nn.Linear(8, 1)

    def forward(self, x):

        rnn_output, hidden_state = self.rnn(x)

        last_time_step = rnn_output[:, -1, :]

        prediction = self.output(last_time_step)

        return prediction

## 5. Understand the Model

self.rnn = nn.RNN(
    input_size=1,
    hidden_size=8,
    num_layers=1,
    batch_first=True
)

input_size=1:

One feature at each time step.

hidden_size=8:

Eight hidden neurons.

num_layers=1:

One RNN layer.

batch_first=True:

Input shape is:

(batch_size, sequence_length, input_size)

## 6. Understand Forward Pass

rnn_output, hidden_state = self.rnn(x)

The RNN processes the entire sequence.

For our input:

Shape = (4, 2, 1)

The RNN produces:

rnn_output shape = (4, 2, 8)

Explanation:

4 = Number of sequences

2 = Number of time steps

8 = Hidden values at each time step

hidden_state shape = (1, 4, 8)

This contains the final hidden state for each sequence.

## 7. Select the Final Time Step

last_time_step = rnn_output[:, -1, :]

Why?

Because we want to predict the output using the final hidden state.

rnn_output contains hidden states from every time step.

rnn_output[:, -1, :] selects the last time step for every sequence.

Shape:

(4, 8)

## 8. Output Layer

prediction = self.output(last_time_step)

We have:

8 hidden values → 1 output value

Output shape:

(4, 1)

## 9. Create Model

model = SimpleRNN()

## 10. Loss Function

loss_function = nn.MSELoss()

We use MSE because this example predicts numerical values.

## 11. Optimizer

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

Adam updates the model's trainable weights and biases using gradients.

## 12. Training Loop

epochs = 200

for epoch in range(epochs):

    prediction = model(X)

    loss = loss_function(prediction, Y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 20 == 0:

        print(
            f"Epoch: {epoch + 1}, Loss: {loss.item():.4f}"
        )

## 13. Understand Training Loop

### Step 1: Forward Pass

prediction = model(X)

The RNN processes the sequences and produces predictions.

### Step 2: Calculate Loss

loss = loss_function(prediction, Y)

Compares predicted values with actual values.

### Step 3: Clear Old Gradients

optimizer.zero_grad()

Clears gradients from the previous training step.

### Step 4: Backpropagation

loss.backward()

Calculates gradients.

For RNN, PyTorch performs Backpropagation Through Time (BPTT).

It sends gradients backwards through the time steps.

### Step 5: Update Parameters

optimizer.step()

Updates the weights and biases using the calculated gradients.

## 14. Make a Prediction

model.eval()

with torch.no_grad():

    test_input = torch.tensor([
        [[5.0], [6.0]]
    ])

    prediction = model(test_input)

    print(prediction)

test_input shape:

(1, 2, 1)

Explanation:

1 = One sequence

2 = Two time steps

1 = One feature at each time step

The model processes the sequence and predicts the next value.

---

# ANN vs RNN — Main Difference

| ANN | RNN |
|---|---|
| Processes input features together | Processes input sequences step by step |
| Does not have recurrent hidden-state memory | Passes hidden state between time steps |
| Has input-to-hidden weights | Has input-to-hidden and hidden-to-hidden weights |
| Usually treats inputs independently | Uses information from previous time steps |
| Uses backpropagation | Uses Backpropagation Through Time (BPTT) |

IMPORTANT:

ANN:

Input → Hidden Layer → Output

RNN:

Input T1 → Hidden State H1 → Input T2 → Hidden State H2 → Output

The main difference is that RNN passes information from the previous time step to the next time step using its hidden state.
