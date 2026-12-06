## ANN vs MLP

### ANN — Artificial Neural Network
- **ANN is the general term** for computer models inspired by how connected neurons process information.
- An ANN contains artificial neurons arranged and connected in some structure.
- ANN is a broad family that includes **MLPs, CNNs, RNNs, LSTMs, and Transformers**.
- So, ANN does not refer to only one specific layer arrangement.

### MLP — Multi-Layer Perceptron
- **MLP is one specific type of ANN**.
- It usually contains:
  1. An input layer
  2. One or more hidden layers
  3. An output layer
- It is typically **fully connected**: every neuron in one layer connects to every neuron in the next layer.
- Information moves forward: **input → hidden layer(s) → output**.
- Hidden layers commonly use activation functions, such as ReLU, to help the network learn nonlinear patterns.

### Example

```python
model = nn.Sequential(
    nn.Linear(1, 3),  # 1 input → 3 hidden neurons
    nn.ReLU(),
    nn.Linear(3, 1)   # 3 hidden neurons → 1 output
)
# ANN: Counting Hidden Layers and Hidden Neurons

## 1. The important difference

When reading an ANN, count these separately:

- **Hidden layers:** The number of intermediate layers between the input and output.
- **Hidden neurons:** The number of neurons inside those hidden layers.
- **Output neurons:** The number of values the model produces as its final output.

The number of `nn.Linear` layers does **not** automatically equal the number of hidden neurons.

---

## 2. Example A — One hidden layer with 3 neurons

```python
model = nn.Sequential(
    nn.Linear(1, 3),
    nn.ReLU(),
    nn.Linear(3, 1)
)
```

### Read each layer

| Code | Meaning |
|---|---|
| `nn.Linear(1, 3)` | Takes 1 input feature and produces 3 values |
| `nn.ReLU()` | Applies an activation function to those 3 values |
| `nn.Linear(3, 1)` | Takes those 3 values and produces 1 output |

### Count

- Input features: **1**
- Hidden layers: **1**
- Hidden neurons: **3**
- Output layers: **1**
- Output neurons: **1**

The network structure is:

```text
Input: 1 feature
       |
       v
Hidden layer: 3 neurons
       |
       v
Output layer: 1 neuron
```

This is an ANN with **1 hidden layer containing 3 hidden neurons**.

---

## 3. Example B — The deeper network

```python
model = nn.Sequential(
    nn.Linear(1, 10),
    nn.ReLU(),
    nn.Linear(10, 6),
    nn.ReLU(),
    nn.Linear(6, 4),
    nn.ReLU(),
    nn.Linear(4, 2),
    nn.ReLU(),
    nn.Linear(2, 1)
)
```

### Read each `nn.Linear(in_features, out_features)`

| Layer | Code | Input values | Output values | Role |
|---|---|---:|---:|---|
| 1 | `nn.Linear(1, 10)` | 1 | 10 | First hidden layer |
| 2 | `nn.Linear(10, 6)` | 10 | 6 | Second hidden layer |
| 3 | `nn.Linear(6, 4)` | 6 | 4 | Third hidden layer |
| 4 | `nn.Linear(4, 2)` | 4 | 2 | Fourth hidden layer |
| 5 | `nn.Linear(2, 1)` | 2 | 1 | Output layer |

### Count the hidden layers

The hidden layers are the intermediate layers before the final output layer:

1. `nn.Linear(1, 10)` → 10 hidden neurons
2. `nn.Linear(10, 6)` → 6 hidden neurons
3. `nn.Linear(6, 4)` → 4 hidden neurons
4. `nn.Linear(4, 2)` → 2 hidden neurons

Therefore:

- Hidden layers: **4**
- Hidden neurons: **10 + 6 + 4 + 2 = 22**
- Output layers: **1**
- Output neurons: **1**

The final `nn.Linear(2, 1)` is not a hidden layer. It produces the model's final prediction.

### Network structure

```text
Input: 1 feature
       |
       v
Hidden layer 1: 10 neurons
       |
       v
Hidden layer 2: 6 neurons
       |
       v
Hidden layer 3: 4 neurons
       |
       v
Hidden layer 4: 2 neurons
       |
       v
Output layer: 1 neuron
```

This network has **4 hidden layers and 22 hidden neurons in total**.

---

## 4. How to count them yourself

For every `nn.Linear(A, B)`:

- `A` = number of values entering that layer
- `B` = number of neurons / values produced by that layer

To count hidden neurons:

1. Identify the final layer that produces the model's output.
2. Do not count that final layer as hidden.
3. Count the output size (`B`) of each earlier `nn.Linear` layer.
4. Add those hidden-layer sizes together.

Example:

```python
nn.Linear(1, 8)  # 8 hidden neurons
nn.Linear(8, 5)  # 5 hidden neurons
nn.Linear(5, 1)  # 1 output neuron
```

- Hidden layers: **2**
- Hidden neurons: **8 + 5 = 13**
- Output neurons: **1**

---

## 5. Remember

- The number after the comma in `nn.Linear(A, B)` tells you how many neurons that layer produces.
- A hidden layer is a layer between the input and output.
- A hidden neuron is one neuron inside a hidden layer.
- `nn.ReLU()` is an activation function; it does not add another layer of neurons.
- The final layer is the output layer, not a hidden layer.
- The number of hidden neurons is a design choice. It is not determined by the number of expected outputs.

**Quick rule:** Count the intermediate layer sizes for hidden neurons. Count the intermediate `nn.Linear` layers for hidden layers.
# ANN / MLP — Deep Learning Notes from Scratch

## 1. What is an ANN?

An **Artificial Neural Network (ANN)** is a machine-learning model made of connected layers of neurons.

Each neuron:
1. Receives numerical input values.
2. Multiplies them by weights.
3. Adds a bias.
4. Applies an activation function.
5. Sends its result to the next layer.

A basic ANN looks like:

```text
Input layer → Hidden layer(s) → Output layer
```

Example:

```text
Input: 1 feature
       |
       v
Hidden layer: 2 neurons
       |
       v
Output layer: 1 neuron
```

**ANN** is the broad name. **MLP (Multi-Layer Perceptron)** usually refers to a feedforward ANN made from fully connected layers.

---

## 2. What is a neuron?

A neuron performs a calculation.

For one input:

```text
input × weight + bias
```

For multiple inputs:

```text
(input1 × weight1)
+ (input2 × weight2)
+ ...
+ bias
```

The result is called the neuron's **weighted sum** or **pre-activation value**. It is commonly written as `z`.

Then an activation function is applied:

```text
z → activation function → neuron output
```

A neuron can be described as:

```text
z = weighted sum + bias
output = activation(z)
```

---

## 3. What are weights?

A **weight** controls how strongly an input affects a neuron's calculation.

For example:

```text
input = 4
weight = 3
```

The weighted input is:

```text
4 × 3 = 12
```

A larger positive weight makes the input contribute more positively.
A negative weight makes it contribute in the opposite direction.
A weight near zero makes that input contribute less.

Weights are **learned by the model during training**.

---

## 4. What is a bias?

A **bias** is an additional learned value added to the weighted sum.

Example:

```text
input = 4
weight = 3
bias = 2

z = (4 × 3) + 2
z = 14
```

The bias allows the neuron to shift its calculation instead of being forced to pass through zero.

Weights and biases are called **parameters**.

---

## 5. What does a layer mean?

A layer is a group of neurons operating at the same stage of the network.

Example:

```python
nn.Linear(1, 3)
```

This means:

- The layer receives 1 input feature per sample.
- The layer produces 3 values.
- It has 3 neurons.
- Each neuron has its own weight and bias.

For `nn.Linear(A, B)`:

- `A` = number of input features / values received by the layer.
- `B` = number of output values produced by the layer.
- `B` is also the number of neurons in that layer.

The input size of one layer must match the output size of the previous layer.

Example:

```python
nn.Linear(1, 3)
nn.Linear(3, 2)
nn.Linear(2, 1)
```

The dimensions connect correctly:

```text
1 → 3 → 2 → 1
```

---

## 6. Input layer, hidden layer, and output layer

### Input

The input is the data given to the model.

Example: if each sample contains one feature:

```text
X = [2]
```

The input has 1 feature.

If each sample contains 5 features:

```text
X = [temperature, humidity, wind, pressure, ...]
```

The input layer receives 5 features.

### Hidden layer

A hidden layer is an intermediate layer between the input and output.

Example:

```python
nn.Linear(1, 3)
```

This is a hidden layer with 3 neurons if another layer follows it to produce the final output.

### Output layer

The output layer produces the model's final prediction.

Examples:

- Predicting one price: 1 output value.
- Predicting three numerical values: 3 output values.
- Classifying among four classes: commonly 4 output scores.

The output size depends on the task.

---

## 7. Hidden layers vs hidden neurons

These are different counts.

Example:

```python
model = nn.Sequential(
    nn.Linear(1, 10),
    nn.ReLU(),
    nn.Linear(10, 6),
    nn.ReLU(),
    nn.Linear(6, 4),
    nn.ReLU(),
    nn.Linear(4, 2),
    nn.ReLU(),
    nn.Linear(2, 1)
)
```

Hidden layers:

1. First hidden layer: 10 neurons
2. Second hidden layer: 6 neurons
3. Third hidden layer: 4 neurons
4. Fourth hidden layer: 2 neurons

Therefore:

- Hidden layers = 4
- Total hidden neurons = 10 + 6 + 4 + 2 = 22
- Output neurons = 1

The final `nn.Linear(2, 1)` is the output layer.

---

## 8. Why use multiple layers?

A single linear layer can learn a linear relationship.

Adding hidden layers and activation functions allows an ANN to learn more complex patterns.

However:

**Stacking linear layers without nonlinear activation functions is still equivalent to one linear transformation.**

For example:

```python
nn.Linear(1, 5)
nn.Linear(5, 3)
nn.Linear(3, 1)
```

Without nonlinear activations between them, the combined calculation is still linear.

Adding activation functions makes the network capable of learning nonlinear relationships.

---

## 9. Activation functions

An activation function is applied to a neuron's weighted sum.

It determines what value the neuron sends forward.

### ReLU

```python
nn.ReLU()
```

Rule:

- Positive input → keep it.
- Negative input → return zero.
- Zero → return zero.

Examples:

```text
ReLU(5)  = 5
ReLU(0)  = 0
ReLU(-3) = 0
```

ReLU is commonly used in hidden layers.

### Leaky ReLU

```python
nn.LeakyReLU()
```

Like ReLU, but negative values are allowed to remain small negative values instead of becoming exactly zero.

### Tanh

```python
nn.Tanh()
```

Produces values between -1 and 1.

### Sigmoid

```python
nn.Sigmoid()
```

Produces values between 0 and 1.

Often used to convert a single output score into a probability for binary classification.

### Softmax

Softmax converts a group of output scores into values that sum to 1.

Often used when choosing among multiple classes.

### Important

The hidden-layer activation and output activation serve different purposes.

- Hidden activation: helps the network learn complex patterns.
- Output activation: depends on what kind of prediction is required.

For a simple regression example, the output layer often has no activation function.

---

# PART 2 — ANN CALCULATION FROM SCRATCH

## 10. The small network we will calculate

Use this ANN:

```text
Input: 1 value
       |
       v
Hidden neuron 1
Hidden neuron 2
       |
       v
Output neuron
```

Its PyTorch structure would be:

```python
nn.Linear(1, 2)
nn.ReLU()
nn.Linear(2, 1)
```

For the hand calculation, we will manually choose the weights and biases.

Input:

```text
x = 2
```

Target, meaning the correct answer:

```text
y = 3
```

### Hidden neuron 1

```text
weight = 1
bias = 0
```

### Hidden neuron 2

```text
weight = -1
bias = 1
```

### Output neuron

```text
weight from hidden neuron 1 = 0.5
weight from hidden neuron 2 = 0.25
bias = 0
```

These are example values for learning. A real model learns its parameters during training.

---

## 11. Step 1 — Calculate hidden neuron 1

Formula:

```text
z1 = input × weight1 + bias1
```

Substitute the values:

```text
z1 = 2 × 1 + 0
z1 = 2
```

Apply ReLU:

```text
h1 = ReLU(2)
h1 = 2
```

Hidden neuron 1 sends forward:

```text
h1 = 2
```

---

## 12. Step 2 — Calculate hidden neuron 2

Formula:

```text
z2 = input × weight2 + bias2
```

Substitute:

```text
z2 = 2 × (-1) + 1
z2 = -2 + 1
z2 = -1
```

Apply ReLU:

```text
h2 = ReLU(-1)
h2 = 0
```

Hidden neuron 2 sends forward:

```text
h2 = 0
```

The hidden layer's output is now:

```text
[2, 0]
```

There are still 2 hidden neurons. ReLU made the second neuron's output zero for this input; it did not remove the neuron.

---

## 13. Step 3 — Calculate the output neuron

The output neuron receives both hidden values.

Formula:

```text
prediction =
    (h1 × output_weight1)
  + (h2 × output_weight2)
  + output_bias
```

Substitute:

```text
prediction =
    (2 × 0.5)
  + (0 × 0.25)
  + 0

prediction = 1 + 0 + 0
prediction = 1
```

The model's prediction is:

```text
prediction = 1
```

The correct target is:

```text
target = 3
```

The prediction is not correct yet.

---

## 14. Step 4 — Calculate the loss

For this example, use Mean Squared Error (MSE).

For one sample:

```text
loss = (prediction - target)²
```

Substitute:

```text
loss = (1 - 3)²
loss = (-2)²
loss = 4
```

The loss is:

```text
4
```

The loss tells us how far the prediction is from the target.

A smaller loss means the prediction is closer to the target, for this loss function.

---

# PART 3 — HOW TRAINING CHANGES THE MODEL

## 15. What does training try to do?

Training tries to adjust the model's weights and biases so that its predictions become closer to the correct targets.

The model does not usually know the correct parameter values at the beginning.

Training repeatedly performs:

```text
Make prediction
      ↓
Calculate loss
      ↓
Calculate gradients
      ↓
Update weights and biases
      ↓
Make another prediction
```

---

## 16. What is a gradient?

A **gradient** tells the optimizer how the loss changes when a parameter changes.

For a simple parameter:

- If changing it upward increases the loss, the gradient is positive.
- If changing it upward decreases the loss, the gradient is negative.
- If the loss does not change with it, the gradient may be zero.

The gradient helps determine how to update the parameter to reduce the loss.

PyTorch calculates gradients using:

```python
loss.backward()
```

This process is called **backpropagation**.

---

## 17. Backpropagation using our example

We calculated:

```text
prediction = 1
target = 3
loss = (prediction - target)² = 4
```

For one sample, the derivative of the loss with respect to the prediction is:

```text
dLoss/dPrediction = 2 × (prediction - target)
```

Substitute:

```text
dLoss/dPrediction = 2 × (1 - 3)
dLoss/dPrediction = -4
```

The negative value tells us that increasing the prediction would reduce the loss, at this point.

### Output weights

The output is:

```text
prediction = h1 × w1 + h2 × w2 + bias
```

Since:

```text
h1 = 2
h2 = 0
```

The gradients for the output parameters are:

```text
gradient of output weight 1 = -4 × 2 = -8
gradient of output weight 2 = -4 × 0 = 0
gradient of output bias = -4
```

The second output weight has zero gradient here because hidden neuron 2 sent a value of zero.

### Hidden layer

The gradient flowing backward to hidden neuron 1 is:

```text
-4 × output_weight1
= -4 × 0.5
= -2
```

Hidden neuron 1 had a positive pre-activation value, so ReLU passes this gradient backward.

Therefore:

```text
gradient of hidden weight 1 = -2 × input
= -2 × 2
= -4

gradient of hidden bias 1 = -2
```

Hidden neuron 2 had a negative pre-activation value:

```text
z2 = -1
```

ReLU produced zero. In this example, ReLU's gradient for that inactive neuron is zero, so its gradients are zero for this training step.

This is a simplified hand calculation of backpropagation for our chosen values.

---

## 18. What does the optimizer do?

The optimizer uses the gradients to update the parameters.

For basic Stochastic Gradient Descent (SGD):

```text
new_parameter = old_parameter - learning_rate × gradient
```

Suppose:

```text
learning_rate = 0.1
```

Output weight 1:

```text
old weight = 0.5
gradient = -8

new weight = 0.5 - (0.1 × -8)
new weight = 1.3
```

Output bias:

```text
old bias = 0
gradient = -4

new bias = 0 - (0.1 × -4)
new bias = 0.4
```

The optimizer updates the parameters in the direction intended to reduce the loss.

In real training, PyTorch calculates these gradients for all trainable parameters automatically.

---

## 19. What is the learning rate?

The learning rate controls how large each parameter update is.

Example:

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1
)
```

- A very large learning rate may cause updates that are too big.
- A very small learning rate may make training slow.
- A suitable learning rate helps the model learn steadily.

The learning rate is a **hyperparameter**. It is chosen by the person training the model, not learned like the weights.

---

# PART 4 — ANN TRAINING IN PYTORCH

## 20. Build the model

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(1, 2),
    nn.ReLU(),
    nn.Linear(2, 1)
)
```

This model has:

- 1 input feature
- 1 hidden layer
- 2 hidden neurons
- ReLU activation
- 1 output neuron

`nn.Sequential` connects the operations in order.

---

## 21. Prepare input data and targets

```python
X = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0]
])

y = torch.tensor([
    [3.0],
    [5.0],
    [7.0],
    [9.0],
    [11.0]
])
```

Each row is one sample.

- `X` contains the input features.
- `y` contains the correct target for each sample.

The model receives `X`, not `y`.

The target `y` is used to calculate the loss during training.

---

## 22. Choose the loss function and optimizer

```python
loss_function = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)
```

`nn.MSELoss()` measures the difference between predictions and targets.

The optimizer updates the model's trainable parameters.

---

## 23. The training loop

```python
for epoch in range(1000):

    # Clear gradients left from the previous training step
    optimizer.zero_grad()

    # Forward pass: make predictions
    prediction = model(X)

    # Compare predictions with the correct targets
    loss = loss_function(prediction, y)

    # Backpropagation: calculate gradients
    loss.backward()

    # Update the model's parameters
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch: {epoch + 1}, "
            f"Loss: {loss.item():.4f}"
        )
```

### What each line means

#### `optimizer.zero_grad()`

Clears gradients from the previous training step.

PyTorch accumulates gradients by default, so we clear them before calculating new ones.

#### `prediction = model(X)`

The input passes through the ANN.

This is called the **forward pass**.

#### `loss = loss_function(prediction, y)`

Compares the model's prediction with the correct target.

#### `loss.backward()`

Calculates gradients for the model's trainable parameters.

This is backpropagation.

#### `optimizer.step()`

Uses the gradients to update the parameters.

#### `epoch`

An epoch means one complete pass through the training data.

In this example, the full dataset is used once per epoch.

---

## 24. Full batch vs mini-batch

The example above passes all 5 samples to the model at once.

That is a **full-batch training step**.

With mini-batch training, the data is divided into smaller groups.

Example:

```text
5 samples
Batch size = 2

Batch 1: samples 1 and 2
Batch 2: samples 3 and 4
Batch 3: sample 5
```

The model updates its parameters after each batch.

Mini-batch training is commonly used for larger datasets.

---

## 25. What does `model.parameters()` mean?

```python
model.parameters()
```

Returns the model's trainable parameters, including weights and biases.

For this ANN:

```python
nn.Linear(1, 2)
nn.Linear(2, 1)
```

The first linear layer has:

- 2 weights
- 2 biases

The second linear layer has:

- 2 weights
- 1 bias

Total trainable parameters:

```text
2 + 2 + 2 + 1 = 7
```

These are the values the optimizer can update during training.

---

## 26. Check the model's predictions

```python
print(model(X))
print(y)
```

The first output shows the model's predictions.

The second output shows the correct targets.

They may not match perfectly. The goal of training is to make the predictions closer to the targets.

---

# PART 5 — IMPORTANT TERMS

## 27. Parameters vs hyperparameters

### Parameters

Values learned by the model during training.

Examples:

- Weights
- Biases

### Hyperparameters

Settings chosen before or during the training setup.

Examples:

- Number of hidden layers
- Number of neurons in each hidden layer
- Learning rate
- Batch size
- Number of epochs
- Choice of optimizer

---

## 28. Forward pass vs backward pass

### Forward pass

Data moves from input to output:

```text
Input → Hidden layer(s) → Output → Prediction
```

### Backward pass

The loss information moves backward through the model to calculate gradients:

```text
Loss → Output layer → Hidden layer(s)
```

The optimizer then updates the parameters.

---

## 29. What ANN can be used for

ANNs can be trained for many tasks, including:

- Regression: predicting a numerical value.
- Binary classification: choosing between two classes.
- Multi-class classification: choosing among multiple classes.
- Pattern recognition: learning patterns from numerical features.

The task determines the output size, loss function, and often the output activation.

---

## 30. What changes when using other architectures?

The general training idea is often similar:

```text
Input → Model → Prediction → Loss → Backpropagation → Parameter update
```

But the model itself changes.

Examples:

- ANN / MLP: fully connected layers.
- CNN: convolutional layers, often for image-like data.
- RNN / LSTM / GRU: recurrent processing, often for sequences.
- Transformer: attention-based processing, often for sequences or other structured representations.

You do not build every architecture by adding layers to a basic ANN. You learn each architecture's components and how to train it.

---

# FINAL SUMMARY

An ANN is a model made from connected layers of neurons.

Each neuron:
1. Receives values.
2. Multiplies them by weights.
3. Adds a bias.
4. Applies an activation function.
5. Sends its result forward.

During training:
1. The model makes a prediction.
2. The loss measures the prediction error.
3. Backpropagation calculates gradients.
4. The optimizer updates weights and biases.
5. The process repeats.

**The central idea to remember:**

```text
Forward pass = make a prediction
Loss = measure how wrong it is
Backward pass = calculate how parameters should change
Optimizer step = update the parameters
```
