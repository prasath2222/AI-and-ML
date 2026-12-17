# RNN (Recurrent Neural Network) — Complete Notes

# 1. What is RNN?

RNN stands for Recurrent Neural Network.

RNN is a neural network designed to process sequential data.

Sequential data means data where the order of values matters.

Examples:
- Text sentences
- Speech
- Stock prices over time
- Weather measurements over time
- Sensor readings

## Why do we need RNN?

Consider a sentence:

"I am learning Artificial Intelligence."

The meaning of a word can depend on the previous words.

An ordinary ANN processes input values without automatically carrying information from one sequence position to the next.

RNN solves this by maintaining a hidden state.

The hidden state carries information from previous time steps.

---

# 2. Understanding Sequential Data

Consider stock prices:

| Time step | Stock price |
|---|---:|
| T1 | 100 |
| T2 | 105 |
| T3 | 110 |
| T4 | 108 |
| T5 | 115 |

This is sequential data.

The order matters because each price belongs to a particular time.

An RNN processes these values in order.

T1 → T2 → T3 → T4 → T5

---

# 3. RNN Architecture

Basic RNN structure:

Input → RNN → Output

But internally, RNN processes the sequence one time step at a time.

Example:

T1 → RNN → Hidden state H1

T2 → RNN → Hidden state H2

T3 → RNN → Hidden state H3

T4 → RNN → Hidden state H4

Each time step receives:
1. Current input
2. Previous hidden state

It produces:
1. Current output
2. New hidden state

The new hidden state carries information forward.

---

# 4. Understanding Hidden State

Hidden state is the memory of an RNN.

Example:

We have a sequence:

[10, 20, 30]

Step 1:
- Input = 10
- Previous hidden state = Initial hidden state
- RNN processes the input.
- Produces hidden state H1.

Step 2:
- Input = 20
- Previous hidden state = H1
- RNN processes the input.
- Produces hidden state H2.

Step 3:
- Input = 30
- Previous hidden state = H2
- RNN processes the input.
- Produces hidden state H3.

The hidden state carries information from earlier time steps.

---

# 5. RNN Weights

RNN has three important weight groups:

1. Input-to-hidden weights
2. Hidden-to-hidden weights
3. Hidden-to-output weights

### Input-to-hidden weights

These process the current input.

### Hidden-to-hidden weights

These process information from the previous hidden state.

### Hidden-to-output weights

These help calculate the output from the hidden state.

Important:

RNN reuses the same weights at every time step.

It does not create a completely new set of weights for every time step.

---

# 6. RNN Input Data Shape

RNN expects three dimensions when using batch_first=True.

(batch_size, sequence_length, input_size)

Meaning:

1. batch_size = Number of sequences.
2. sequence_length = Number of time steps in each sequence.
3. input_size = Number of features at each time step.

Example:

We have:

- 4 sequences
- 3 time steps per sequence
- 2 features at each time step

Input shape:

(4, 3, 2)

Example data:

Sequence 1:

T1 = [10, 20]
T2 = [15, 25]
T3 = [20, 30]

Sequence 2:

T1 = [12, 22]
T2 = [17, 27]
T3 = [22, 32]

Each sequence contains 3 time steps.

Each time step contains 2 features.

---

# 7. Important RNN Parameters in PyTorch

We use:

nn.RNN()

Example:

self.rnn = nn.RNN(
    input_size=2,
    hidden_size=8,
    num_layers=1,
    batch_first=True
)

### input_size=2

Each time step contains 2 input features.

### hidden_size=8

The RNN maintains 8 hidden values at each time step.

### num_layers=1

We have one RNN layer.

### batch_first=True

Input shape follows:

(batch_size, sequence_length, input_size)

---

# 8. RNN Output Shape

Suppose input shape is:

(4, 3, 2)

Our RNN:

nn.RNN(
    input_size=2,
    hidden_size=8,
    num_layers=1,
    batch_first=True
)

When we execute:

output, hidden_state = self.rnn(x)

Output shape:

(4, 3, 8)

Hidden state shape:

(1, 4, 8)

Why?

Output:
- 4 sequences
- 3 time steps
- 8 hidden values per time step

Hidden state:
- 1 RNN layer
- 4 sequences
- 8 hidden values for the final time step

---

# 9. Selecting the Final Time Step

Suppose:

output.shape = (4, 3, 8)

We can select the final time step:

last_output = output[:, -1, :]

Shape:

(4, 8)

Why?

We select:
- All 4 sequences
- The final time step
- All 8 hidden values

Now we have 8 values per sequence.

We can pass these values to a Linear layer.

---

# 10. RNN Output Layer

Example:

self.output = nn.Linear(8, 1)

Why 8?

Because our RNN produces 8 hidden values for the final time step.

Why 1?

Because we want one prediction per sequence.

Example:

last_output = output[:, -1, :]

prediction = self.output(last_output)

Prediction shape:

(4, 1)

---

# 11. Complete RNN Code in PyTorch

import torch
import torch.nn as nn

# Dataset

x = torch.tensor([
    [
        [10.0, 20.0],
        [15.0, 25.0],
        [20.0, 30.0]
    ],
    [
        [12.0, 22.0],
        [17.0, 27.0],
        [22.0, 32.0]
    ],
    [
        [14.0, 24.0],
        [19.0, 29.0],
        [24.0, 34.0]
    ],
    [
        [16.0, 26.0],
        [21.0, 31.0],
        [26.0, 36.0]
    ]
])

y = torch.tensor([
    [35.0],
    [37.0],
    [39.0],
    [41.0]
])


# RNN Model

class rnn(nn.Module):

    def __init__(self):
        super().__init__()

        self.rnn = nn.RNN(
            input_size=2,
            hidden_size=8,
            num_layers=1,
            batch_first=True
        )

        self.output = nn.Linear(8, 1)

    def forward(self, x):

        output, hidden_state = self.rnn(x)

        last_output = output[:, -1, :]

        prediction = self.output(last_output)

        return prediction


# Create Model

model = rnn()


# Loss Function

loss_function = nn.MSELoss()


# Optimizer

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.0001
)


# Training

epochs = 200

for i in range(epochs):

    prediction = model(x)

    loss = loss_function(prediction, y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()


# Final Prediction

print("Prediction:", model(x).detach())

---

# 12. Understanding the RNN Training Process

RNN training follows the same general training process as ANN and CNN.

Step 1: Forward propagation

prediction = model(x)

RNN processes the sequence and produces predictions.

Step 2: Calculate loss

loss = loss_function(prediction, y)

Calculate the difference between predictions and actual values.

Step 3: Clear old gradients

optimizer.zero_grad()

Step 4: Backpropagation

loss.backward()

Calculate gradients for trainable parameters.

For RNN, this involves Backpropagation Through Time (BPTT).

Step 5: Update parameters

optimizer.step()

Update weights and biases.

Repeat for multiple epochs.

---

# 13. Backpropagation Through Time (BPTT)

BPTT means Backpropagation Through Time.

RNN processes data across multiple time steps.

During training, errors are propagated backward through those time steps.

Example:

Forward direction:

T1 → T2 → T3 → T4

Backward direction:

T4 → T3 → T2 → T1

This allows the model to calculate gradients through the sequence.

The optimizer then updates the shared RNN weights.

---

# 14. ANN vs CNN vs RNN

| Feature | ANN | CNN | RNN |
|---|---|---|---|
| Main purpose | General input-output learning | Local pattern detection | Sequential data processing |
| Input structure | Usually 2D | 3D for Conv1d | 3D with batch_first=True |
| Uses hidden state | No | No | Yes |
| Uses convolution | No | Yes | No |
| Processes sequence order | Not automatically | Depends on architecture | Yes |
| Common applications | Tabular data | Images, audio, time series | Text, speech, time series |

---

# 15. Important RNN Limitations

### Vanishing Gradient

When sequences become long, gradients can become extremely small.

This makes learning long-term relationships difficult.

### Exploding Gradient

Gradients can become extremely large during training.

This can make training unstable.

### Long-term Memory Problem

Basic RNNs can struggle to remember information from far earlier time steps.

---

# 16. RNN Variants

There are three important recurrent architectures:

1. Basic RNN
2. LSTM (Long Short-Term Memory)
3. GRU (Gated Recurrent Unit)

### Basic RNN

Uses a hidden state to carry information across time steps.

### LSTM

Uses gates and a cell state to help retain important information over longer sequences.

### GRU

Uses gates to control information flow, with a simpler structure than LSTM.

---

# 17. Final Summary

RNN:

- Designed for sequential data.
- Processes one time step after another.
- Uses a hidden state to carry information.
- Reuses the same weights across time steps.
- Uses input_size to define features per time step.
- Uses hidden_size to define hidden values.
- Uses BPTT during training.
- Can be used for text, speech and time-series problems.

RNN Training Sequence:

Input Sequence
       ↓
RNN
       ↓
Hidden States
       ↓
Final Time-Step Output
       ↓
Linear Layer
       ↓
Prediction
       ↓
Loss
       ↓
Backpropagation Through Time
       ↓
Optimizer
       ↓
Updated Weights
