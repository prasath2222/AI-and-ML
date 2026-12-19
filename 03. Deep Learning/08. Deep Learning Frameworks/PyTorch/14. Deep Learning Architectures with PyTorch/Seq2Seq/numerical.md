# Seq2Seq — Complete Numerical Notes

## 1. What Is Seq2Seq?

Seq2Seq stands for **Sequence-to-Sequence**.

It is an architecture that converts one input sequence into another output sequence.

Example:

```text
Input Sequence:
[2, 4, 6]
      ↓
    Seq2Seq
      ↓
Output Sequence:
[4, 6, 8]
```

Unlike RNN, LSTM and GRU examples where we predict one final value, Seq2Seq generates an entire output sequence.

### Applications

- Language translation.
- Text summarization.
- Speech recognition.
- Text generation.
- Time-series forecasting.
- Sequence prediction.

---

## 2. Understanding Encoder and Decoder

Seq2Seq has two main components:

1. Encoder
2. Decoder

### Encoder

The encoder receives and processes the complete input sequence.

Its job is to understand the input and create a representation of it.

Example:

```text
Input: [2, 4, 6]
       ↓
     Encoder
       ↓
Encoder Final Hidden State
```

### Decoder

The decoder receives information from the encoder.

Its job is to generate the output sequence.

Example:

```text
Encoder Information
       ↓
     Decoder
       ↓
Output: [4, 6, 8]
```

Important:

- Encoder processes the input sequence.
- Decoder generates the output sequence.
- The encoder's final hidden state initializes the decoder's hidden state.

---

## 3. Understanding the Complete Architecture

```text
INPUT SEQUENCE

[2] → [4] → [6]
       ↓
     ENCODER
       ↓
Encoder Final Hidden State
       ↓
     DECODER
       ↓
[4] → [6] → [8]
       ↓
OUTPUT SEQUENCE
```

The encoder and decoder can each use:

- RNN
- LSTM
- GRU

For our example, we will use GRU for both.

---

## 4. Numerical Dataset

Our goal is to convert one sequence into another.

| Sequence | Input 1 | Input 2 | Input 3 | Output 1 | Output 2 | Output 3 |
|---|---:|---:|---:|---:|---:|---:|
| Row 1 | 2 | 4 | 6 | 4 | 6 | 8 |
| Row 2 | 4 | 6 | 8 | 6 | 8 | 10 |
| Row 3 | 6 | 8 | 10 | 8 | 10 | 12 |
| Row 4 | 8 | 10 | 12 | 10 | 12 | 14 |
| Row 5 | 10 | 12 | 14 | 12 | 14 | 16 |

For Row 1:

`Input = [2, 4, 6]`

`Actual Output = [4, 6, 8]`

Important:

- Each input sequence has 3 time steps.
- Each target output sequence has 3 time steps.
- We want to predict all 3 output values.

---

## 5. Understanding Encoder Time Steps

Input sequence:

`[2, 4, 6]`

The encoder processes it sequentially.

```text
Time Step 1
Input = 2
       ↓
Encoder Hidden State 1

Time Step 2
Input = 4
Previous Hidden State + Current Input
       ↓
Encoder Hidden State 2

Time Step 3
Input = 6
Previous Hidden State + Current Input
       ↓
Encoder Hidden State 3
```

After processing all three time steps, the encoder produces its final hidden state.

This final hidden state is passed to the decoder.

Important:

- The encoder reuses its previous hidden memory at every time step.
- The encoder uses the same weights across all time steps.
- The encoder produces a hidden-state result at every time step.
- Its final hidden state is passed to the decoder.

---

## 6. Understanding Decoder Time Steps

The decoder receives the encoder's final hidden state.

It generates the output sequence one time step at a time.

```text
Encoder Final Hidden State
          ↓
        Decoder
          ↓
Output Time Step 1 → 4
          ↓
Output Time Step 2 → 6
          ↓
Output Time Step 3 → 8
```

The decoder maintains and updates its own hidden state at every output time step.

Important:

- The encoder has its own hidden memory.
- The decoder starts with the encoder's final hidden memory.
- The decoder reuses its previous hidden memory at each output time step.
- The decoder produces one output at each time step.

---

## 7. What Is the Start Token?

The decoder needs an initial input before it can generate its first output.

This is called the **Start Token**.

For our numerical example:

`Start Token = 0`

The decoder receives:

| Decoder Time Step | Decoder Input | Target Output |
|---|---:|---:|
| T1 | 0 (Start Token) | 4 |
| T2 | 4 | 6 |
| T3 | 6 | 8 |

During training, we provide the actual previous target value as the next decoder input.

This is called **Teacher Forcing**.

For example:

- First step: input 0, predict 4.
- Second step: input actual value 4, predict 6.
- Third step: input actual value 6, predict 8.

---

# Seq2Seq — Forward Propagation

## 1. Encoder Processing

Input sequence:

`[2, 4, 6]`

The encoder processes all three values.

At each time step:

`Current Input + Previous Hidden State`

The encoder creates a new hidden state.

After the final time step:

`Encoder Final Hidden State`

This is passed to the decoder.

## 2. Decoder Processing

The decoder starts with:

`Start Token = 0`

It receives the encoder's final hidden state.

The decoder then generates:

| Time Step | Decoder Input | Expected Output |
|---|---:|---:|
| T1 | 0 | 4 |
| T2 | 4 | 6 |
| T3 | 6 | 8 |

Each predicted output is compared with its corresponding actual output.

## 3. Calculate Loss

We use Mean Squared Error.

`MSE = Mean of (Predicted Output - Actual Output)²`

The loss measures how far the predicted output sequence is from the actual output sequence.

## 4. Backpropagation

During training:

1. Encoder processes the input sequence.
2. Decoder generates the output sequence.
3. Loss is calculated.
4. Gradients travel backward through the decoder.
5. Gradients also travel backward through the encoder.
6. Optimizer updates both networks' parameters.

This is backpropagation through the complete encoder-decoder network.

---

# Seq2Seq — Training and Optimizer

## 1. Which Parameters Are Updated?

The optimizer updates:

### Encoder

- Encoder input weights.
- Encoder recurrent weights.
- Encoder biases.

### Decoder

- Decoder input weights.
- Decoder recurrent weights.
- Decoder biases.

### Output Layer

- Output weights.
- Output bias.

Both encoder and decoder learn during training.

## 2. Training Cycle

```text
Input Sequence
      ↓
Encoder
      ↓
Encoder Final Hidden State
      ↓
Decoder
      ↓
Output Sequence
      ↓
Calculate Loss
      ↓
Backpropagation
      ↓
Calculate Gradients
      ↓
Optimizer
      ↓
Update Encoder + Decoder Weights
      ↓
Forward Propagation Again
```

---

# Seq2Seq — PyTorch Implementation

## 1. Input Shape

Our input shape:

`[5, 3, 1]`

- 5 = input sequences.
- 3 = input time steps per sequence.
- 1 = input feature per time step.

Target shape:

`[5, 3, 1]`

- 5 = target sequences.
- 3 = output time steps per sequence.
- 1 = output feature per time step.

## 2. Encoder

We use:

`nn.GRU(input_size=1, hidden_size=3, batch_first=True)`

The encoder returns:

- `encoder_output` = hidden-state results from all input time steps.
- `encoder_hidden` = final hidden-state results for all input sequences.

Shapes:

`encoder_output = [5, 3, 3]`

`encoder_hidden = [1, 5, 3]`

## 3. Decoder

We use another GRU.

The decoder receives:

- One decoder input at each output time step.
- The encoder's final hidden state as its initial hidden state.

The decoder produces hidden-state results at every output time step.

## 4. Output Layer

We use:

`nn.Linear(3, 1)`

It converts the decoder's 3 hidden-state values into one predicted output value at each time step.

Final prediction shape:

`[5, 3, 1]`

## 5. Teacher Forcing

During training:

- First decoder input = start token (0).
- Second decoder input = actual first target (4).
- Third decoder input = actual second target (6).

During inference, we do not have actual target values.

Therefore, we use the decoder's own previous prediction as the next input.

## 6. Complete PyTorch Code

The following is the complete implementation in one code block.

```python
import torch
import torch.nn as nn

# ==================================
# 1. Training Dataset
# ==================================

X = torch.tensor([
    [[2.0], [4.0], [6.0]],
    [[4.0], [6.0], [8.0]],
    [[6.0], [8.0], [10.0]],
    [[8.0], [10.0], [12.0]],
    [[10.0], [12.0], [14.0]]
])

Y = torch.tensor([
    [[4.0], [6.0], [8.0]],
    [[6.0], [8.0], [10.0]],
    [[8.0], [10.0], [12.0]],
    [[10.0], [12.0], [14.0]],
    [[12.0], [14.0], [16.0]]
])


# ==================================
# 2. Seq2Seq Model
# ==================================

class Seq2Seq(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder
        self.encoder = nn.GRU(
            input_size=1,
            hidden_size=3,
            batch_first=True
        )

        # Decoder
        self.decoder = nn.GRU(
            input_size=1,
            hidden_size=3,
            batch_first=True
        )

        # Output layer
        self.output = nn.Linear(3, 1)

    def forward(self, x, target):

        # Encoder processes input sequence
        encoder_output, encoder_hidden = self.encoder(x)

        # Encoder final hidden state initializes decoder
        decoder_hidden = encoder_hidden

        # Start token for every sequence
        decoder_input = torch.zeros(
            x.size(0), 1, 1,
            device=x.device
        )

        predictions = []

        # Decoder generates output sequence
        for t in range(target.size(1)):

            decoder_output, decoder_hidden = self.decoder(
                decoder_input,
                decoder_hidden
            )

            prediction = self.output(decoder_output)

            predictions.append(prediction)

            # Teacher forcing
            if t < target.size(1) - 1:
                decoder_input = target[:, t:t+1, :]

        # Combine all predicted time steps
        return torch.cat(predictions, dim=1)

    # ==================================
    # 3. Inference Without Teacher Forcing
    # ==================================

    def generate(self, x, output_steps):

        encoder_output, encoder_hidden = self.encoder(x)

        decoder_hidden = encoder_hidden

        decoder_input = torch.zeros(
            x.size(0), 1, 1,
            device=x.device
        )

        predictions = []

        for t in range(output_steps):

            decoder_output, decoder_hidden = self.decoder(
                decoder_input,
                decoder_hidden
            )

            prediction = self.output(decoder_output)

            predictions.append(prediction)

            # Use own prediction as next input
            decoder_input = prediction

        return torch.cat(predictions, dim=1)


# ==================================
# 4. Create Model
# ==================================

model = Seq2Seq()

# Loss function
loss_function = nn.MSELoss()

# Optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001
)


# ==================================
# 5. Training Loop
# ==================================

epochs = 200

for epoch in range(epochs):

    # Forward propagation
    prediction = model(X, Y)

    # Calculate loss
    loss = loss_function(prediction, Y)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update encoder and decoder parameters
    optimizer.step()

    if (epoch + 1) % 20 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )


# ==================================
# 6. Final Training Predictions
# ==================================

model.eval()

with torch.no_grad():

    final_prediction = model(X, Y)

    print("\nTeacher-forced Predictions:")
    print(final_prediction)

    print("\nActual Output:")
    print(Y)


# ==================================
# 7. Inference Predictions
# ==================================

with torch.no_grad():

    generated_output = model.generate(
        X,
        output_steps=3
    )

    print("\nGenerated Output Without Teacher Forcing:")
    print(generated_output)
```

---

# Important Differences — RNN vs LSTM vs GRU vs Seq2Seq

| Feature | RNN | LSTM | GRU | Seq2Seq |
|---|---|---|---|---|
| Architecture type | Recurrent network | Recurrent network | Recurrent network | Encoder-decoder architecture |
| Encoder | Not required | Not required | Not required | Yes |
| Decoder | Not required | Not required | Not required | Yes |
| Hidden state | Yes | Yes | Yes | Depends on chosen network |
| Cell state | No | Yes | No | Depends on chosen network |
| Gates | No | Four gate-related calculations | Two gates | Depends on chosen network |
| Main purpose | Process sequences | Process sequences with controlled memory | Process sequences with gated memory | Convert one sequence into another |

---

# Important Seq2Seq Concepts

## 1. Encoder

Processes the complete input sequence and produces a representation.

## 2. Decoder

Uses encoder information to generate the output sequence.

## 3. Context

Information passed from the encoder to the decoder.

In our basic GRU example, the encoder's final hidden state provides the context.

## 4. Start Token

The initial input provided to the decoder.

## 5. Teacher Forcing

Uses actual previous target values as decoder inputs during training.

## 6. Autoregressive Generation

Uses the decoder's own previous predictions as inputs when generating future outputs.

## 7. Attention

An additional mechanism that lets the decoder access relevant encoder outputs instead of relying only on the encoder's final hidden state.

## 8. Seq2Seq Applications

- Language translation.
- Text summarization.
- Speech recognition.
- Text generation.
- Time-series forecasting.
- Sequence prediction.

---

**Seq2Seq Complete Training Cycle:**

`Input Sequence → Encoder → Final Hidden State → Decoder → Output Sequence → Loss → Backpropagation → Optimizer → Updated Parameters`