Attention Mechanism — Dataset, Network, Scores and Weights

1. What Is Attention Mechanism?

Attention is a mechanism that helps a neural network identify which parts of the input sequence are important for the current output.

In basic Seq2Seq:

- Encoder processes the complete input sequence.
- Its final hidden state is passed to the decoder.
- The decoder uses that information to generate the output.

One limitation is that the decoder mainly depends on the encoder's final hidden state.

Attention improves this by allowing the decoder to look at all encoder time-step outputs.

Example

Suppose we have this input sentence:

"I love machine learning"

When generating an output, the decoder can look at all three input words and give different importance to each word.

Input:
I       love       machine learning
↓         ↓              ↓
Encoder processes all words
             ↓
       Attention
             ↓
   Selects relevant information
             ↓
          Decoder
             ↓
       Output word

Applications

- Language translation.
- Text summarization.
- Text generation.
- Speech recognition.
- Sequence prediction.
- Transformers.

---

2. Understanding Attention

Attention has three important components:

1. Query
2. Key
3. Value

Query (Q)

The query represents what the decoder is currently looking for.

Example:

The decoder wants information to generate its next output.

Key (K)

Keys represent the information available from each encoder time step.

The attention mechanism compares the query with these keys.

Value (V)

Values contain the actual information that can be collected from the encoder time steps.

The attention mechanism uses the attention weights to combine these values.

Simple Understanding

- Query = What information are we looking for?
- Key = What information is available?
- Value = What information will we collect?

---

3. Understanding Attention Scores

The attention mechanism compares the query with every key.

This produces an attention score for each input time step.

Example:

Suppose the encoder has three time steps.

Encoder Time Step 1 → Key 1
Encoder Time Step 2 → Key 2
Encoder Time Step 3 → Key 3

The decoder produces a query.

The attention mechanism compares the query with all three keys.

Query
  ↓
Compare with Key 1 → Score 1
Compare with Key 2 → Score 2
Compare with Key 3 → Score 3

Higher attention scores mean greater relevance before normalization.

---

4. Softmax — Attention Weights

Attention scores are passed through Softmax.

Softmax converts the scores into weights between 0 and 1.

All attention weights add up to 1.

Example:

Time Step| Attention Score| Attention Weight
T1| 1| 0.4223
T2| 0| 0.1554
T3| 1| 0.4223
Total| | 1.0000

The attention mechanism assigns different importance to different time steps.

Important:

- Higher weight = more attention.
- Lower weight = less attention.
- All weights together equal 1.

---

Attention — Numerical Forward Propagation

1. Numerical Example

We will use a simple example with three encoder time steps.

Each encoder time step produces two values.

Encoder outputs:

Time Step 1 → [1, 0]
Time Step 2 → [0, 1]
Time Step 3 → [1, 1]

The decoder produces the query:

"Query = [1, 0]"

For this example, we use dot-product attention.

2. Calculate Attention Scores

We compare the query with each encoder key using multiplication and addition.

Formula:

"Attention Score = Query × Key"

Time Step 1

Query:

"[1, 0]"

Key:

"[1, 0]"

Calculation:

"(1 × 1) + (0 × 0) = 1"

Score 1:

"1"

Time Step 2

Query:

"[1, 0]"

Key:

"[0, 1]"

Calculation:

"(1 × 0) + (0 × 1) = 0"

Score 2:

"0"

Time Step 3

Query:

"[1, 0]"

Key:

"[1, 1]"

Calculation:

"(1 × 1) + (0 × 1) = 1"

Score 3:

"1"

Final attention scores:

"[1, 0, 1]"

---

3. Apply Softmax

We apply Softmax to:

"[1, 0, 1]"

Formula:

"Softmax(x) = exp(x) / Sum of all exp(x) values"

The approximate exponential values are:

Score| Exponential
1| 2.7183
0| 1.0000
1| 2.7183

Total:

"2.7183 + 1 + 2.7183 = 6.4366"

Now calculate the attention weights.

Time Step 1

"2.7183 / 6.4366 = 0.4223"

Time Step 2

"1 / 6.4366 = 0.1554"

Time Step 3

"2.7183 / 6.4366 = 0.4223"

Final attention weights:

"[0.4223, 0.1554, 0.4223]"

---

4. Calculate Context Vector

Now we use the attention weights to combine the encoder's values.

Formula:

"Context = (Weight 1 × Value 1) + (Weight 2 × Value 2) + (Weight 3 × Value 3)"

Our values:

Value 1 = [1, 0]
Value 2 = [0, 1]
Value 3 = [1, 1]

Our attention weights:

Weight 1 = 0.4223
Weight 2 = 0.1554
Weight 3 = 0.4223

Calculate First Context Value

"(0.4223 × 1) + (0.1554 × 0) + (0.4223 × 1)"

"= 0.8446"

Calculate Second Context Value

"(0.4223 × 0) + (0.1554 × 1) + (0.4223 × 1)"

"= 0.5777"

Final context vector:

"[0.8446, 0.5777]"

This is the weighted combination of all three encoder values.

---

5. Understanding the Complete Numerical Result

Time Step| Encoder Value| Attention Weight
T1| [1, 0]| 0.4223
T2| [0, 1]| 0.1554
T3| [1, 1]| 0.4223

Final context:

"[0.8446, 0.5777]"

Important:

- Attention scores measure relevance.
- Softmax converts scores into attention weights.
- Attention weights determine how much each encoder value contributes.
- The context vector combines the encoder values.

---

6. How Attention Works Inside Seq2Seq

In Seq2Seq with attention:

1. Encoder processes the complete input sequence.
2. Encoder produces hidden-state outputs for every time step.
3. Decoder produces its current hidden state.
4. The decoder hidden state is used as the query.
5. Encoder outputs provide keys and values.
6. Attention calculates scores.
7. Softmax converts scores into attention weights.
8. Attention weights combine encoder values into a context vector.
9. Context is combined with decoder information.
10. Output layer generates the prediction.

Complete Architecture

Input Sequence
      ↓
    Encoder
      ↓
Encoder Outputs at All Time Steps
      ↓
    Attention
      ↑
Decoder Current Hidden State
      ↓
Attention Scores
      ↓
Softmax
      ↓
Attention Weights
      ↓
Context Vector
      ↓
Combine with Decoder Output
      ↓
Output Layer
      ↓
Prediction

---

Attention — Backpropagation

1. What Happens During Training?

The model generates an output using attention.

The prediction is compared with the actual output.

Loss is calculated.

2. Backpropagation

Gradients travel backward through:

- Output layer.
- Context combination.
- Attention weights.
- Attention scores.
- Decoder.
- Encoder.

The model learns to improve its parameters.

3. Which Parameters Are Updated?

For a learned attention architecture, the optimizer can update:

- Encoder weights and biases.
- Decoder weights and biases.
- Attention query/key projection weights, if used.
- Attention scoring parameters, if used.
- Output layer weights and biases.

Important:

In basic dot-product attention, the score calculation itself does not require separate trainable attention weights. The encoder and decoder still learn through backpropagation.

---

Attention — Different Types

1. Dot-Product Attention

Compares query and key using multiplication and addition.

"Score = Query × Key"

This is the method we used in our numerical example.

2. Scaled Dot-Product Attention

Divides the dot-product score by the square root of the key dimension.

Formula:

"Score = (Q × K transpose) / √d"

This helps control the size of scores when dimensions become large.

It is widely used in Transformers.

3. Additive Attention

Uses a small neural network to calculate the attention score.

It learns how to compare query and key.

Also known as Bahdanau attention.

---

Attention — PyTorch Implementation

1. Input Shape

Our input shape:

"[5, 3, 1]"

- 5 = sequences.
- 3 = input time steps.
- 1 = input feature per time step.

Target shape:

"[5, 3, 1]"

- 5 = target sequences.
- 3 = output time steps.
- 1 = output feature per time step.

2. Encoder

We use GRU.

"nn.GRU(input_size=1, hidden_size=3, batch_first=True)"

The encoder produces:

"encoder_output.shape = [5, 3, 3]"

"encoder_hidden.shape = [1, 5, 3]"

The important difference from basic Seq2Seq is that attention uses all three encoder time-step outputs.

3. Query, Key and Value

For our implementation:

- Query = current decoder output.
- Key = encoder outputs.
- Value = encoder outputs.

The attention mechanism compares the decoder output with every encoder output.

4. Attention Scores

We calculate dot products between the decoder query and encoder keys.

For every decoder time step, we get three attention scores.

5. Softmax

We apply Softmax across the three encoder time steps.

This produces three attention weights.

6. Context Vector

We multiply the attention weights with the encoder values.

The result is one context vector for each decoder time step.

7. Output Layer

We combine:

- Decoder output: 3 values.
- Context vector: 3 values.

Combined size:

"3 + 3 = 6"

Therefore, we use:

"nn.Linear(6, 1)"

The output layer generates one prediction at each decoder time step.

---

8. Complete PyTorch Code

This complete example includes:

- Training dataset.
- GRU encoder.
- GRU decoder.
- Dot-product attention.
- Attention scores.
- Softmax weights.
- Context vector.
- Output layer.
- Teacher forcing.
- Training loop.
- Inference without teacher forcing.

import torch
import torch.nn as nn
import torch.nn.functional as F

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
# 2. Attention Seq2Seq Model
# ==================================

class AttentionSeq2Seq(nn.Module):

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

        # Combine decoder output + context
        self.output = nn.Linear(6, 1)

    # ==================================
    # 3. Attention Calculation
    # ==================================

    def attention(self, decoder_output, encoder_output):

        # Query from decoder
        query = decoder_output

        # Keys and values from encoder
        keys = encoder_output
        values = encoder_output

        # Calculate attention scores
        scores = torch.bmm(
            query,
            keys.transpose(1, 2)
        )

        # Convert scores into attention weights
        attention_weights = F.softmax(
            scores,
            dim=-1
        )

        # Calculate context vector
        context = torch.bmm(
            attention_weights,
            values
        )

        return context, attention_weights

    # ==================================
    # 4. Forward Propagation
    # ==================================

    def forward(self, x, target):

        # Encoder
        encoder_output, encoder_hidden = self.encoder(x)

        # Initialize decoder memory
        decoder_hidden = encoder_hidden

        # Start token
        decoder_input = torch.zeros(
            x.size(0), 1, 1,
            device=x.device
        )

        predictions = []

        # Decoder
        for t in range(target.size(1)):

            decoder_output, decoder_hidden = self.decoder(
                decoder_input,
                decoder_hidden
            )

            # Attention
            context, attention_weights = self.attention(
                decoder_output,
                encoder_output
            )

            # Combine decoder output and context
            combined = torch.cat(
                [decoder_output, context],
                dim=-1
            )

            # Generate prediction
            prediction = self.output(combined)

            predictions.append(prediction)

            # Teacher forcing
            if t < target.size(1) - 1:
                decoder_input = target[:, t:t+1, :]

        return torch.cat(predictions, dim=1)

    # ==================================
    # 5. Inference Without Teacher Forcing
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

            context, attention_weights = self.attention(
                decoder_output,
                encoder_output
            )

            combined = torch.cat(
                [decoder_output, context],
                dim=-1
            )

            prediction = self.output(combined)

            predictions.append(prediction)

            # Use own prediction as next input
            decoder_input = prediction

        return torch.cat(predictions, dim=1)


# ==================================
# 6. Create Model
# ==================================

model = AttentionSeq2Seq()

loss_function = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001
)


# ==================================
# 7. Training Loop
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

    # Update parameters
    optimizer.step()

    if (epoch + 1) % 20 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )


# ==================================
# 8. Final Predictions
# ==================================

model.eval()

with torch.no_grad():

    final_prediction = model(X, Y)

    print("\nTeacher-forced Predictions:")
    print(final_prediction)

    print("\nActual Output:")
    print(Y)


# ==================================
# 9. Inference Predictions
# ==================================

with torch.no_grad():

    generated_output = model.generate(
        X,
        output_steps=3
    )

    print("\nGenerated Output Without Teacher Forcing:")
    print(generated_output)

---

Important Differences — Seq2Seq vs Attention

Feature| Basic Seq2Seq| Seq2Seq with Attention
Encoder| Yes| Yes
Decoder| Yes| Yes
Encoder final hidden state| Used| Used to initialize decoder
All encoder outputs| Not directly used by decoder| Used by attention
Attention scores| No| Yes
Attention weights| No| Yes
Context vector| Basic encoder representation| Recalculated using attention
Output generation| Decoder| Decoder with attention context

---

Important Attention Concepts

1. Query

Represents what the decoder is currently looking for.

2. Key

Represents information available from each encoder time step.

3. Value

Contains the information combined using attention weights.

4. Attention Score

Measures how relevant each key is to the query.

5. Softmax

Converts attention scores into weights.

6. Attention Weights

Determine how much each encoder value contributes to the context vector.

7. Context Vector

The weighted combination of encoder values.

8. Self-Attention

A mechanism where a sequence's elements calculate attention with other elements of the same sequence.

9. Multi-Head Attention

Uses multiple attention heads to learn different relationships between sequence elements.

10. Attention Applications

- Language translation.
- Text summarization.
- Text generation.
- Speech recognition.
- Transformers.
- Large Language Models.

---

Attention Complete Cycle:

"Query + Keys → Attention Scores → Softmax → Attention Weights → Weighted Values → Context Vector → Decoder Output → Prediction → Loss → Backpropagation → Optimizer"