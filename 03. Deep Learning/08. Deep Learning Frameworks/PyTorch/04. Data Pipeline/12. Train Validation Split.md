# 12. Train Validation Split

## 1. What is Train Validation Split?

When training a machine learning model, we usually divide our dataset into different parts.

Two important parts are:

- Training data
- Validation data

### Training data

Training data is used by the model to learn patterns and adjust its parameters.

### Validation data

Validation data is used to evaluate how the model performs on data it did not directly train on during that training process.

---

## 2. Why Split the Dataset?

If we use all our data to train the model, we won't have a separate dataset to evaluate how well the model performs on unseen samples.

By splitting the dataset, we can:

- Train the model using training data.
- Evaluate its performance using validation data.
- Detect potential overfitting.
- Compare different models.

---

## 3. Train and Validation Sizes

Suppose we have 100 samples.

We divide them:

| Dataset | Samples |
|---|---:|
| Training data | 80 |
| Validation data | 20 |
| Total | 100 |

The model learns from the 80 training samples.

We evaluate it using the remaining 20 validation samples.

---

## 4. Splitting Data Using PyTorch

```python
import torch
from torch.utils.data import TensorDataset, random_split

X = torch.randn(100, 5)

y = torch.randn(100, 1)

dataset = TensorDataset(X, y)

train_size = 80
val_size = 20

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size]
)
```

### Explanation

- `X` contains 100 samples with 5 input features each.
- `y` contains 100 corresponding targets.
- `TensorDataset` combines the inputs and targets.
- `random_split()` randomly divides the dataset.
- `train_dataset` contains 80 samples.
- `val_dataset` contains 20 samples.

---

## 5. Creating DataLoaders

We can create separate DataLoaders for training and validation.

```python
from torch.utils.data import DataLoader

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False
)
```

### Training DataLoader

- Supplies training samples in batches.
- `shuffle=True` randomizes the training sample order.

### Validation DataLoader

- Supplies validation samples in batches.
- `shuffle=False` keeps the validation sample order unchanged.

---

## 6. Training and Validation Workflow

```python
for epoch in range(100):

    # Training
    model.train()

    for batch_X, batch_y in train_loader:

        optimizer.zero_grad()

        prediction = model(batch_X)

        loss = loss_function(prediction, batch_y)

        loss.backward()

        optimizer.step()

    # Validation
    model.eval()

    with torch.no_grad():

        for batch_X, batch_y in val_loader:

            prediction = model(batch_X)

            loss = loss_function(prediction, batch_y)
```

This code demonstrates the general training and validation workflow.

---

## 7. model.train() and model.eval()

### model.train()

```python
model.train()
```

Sets the model to training mode.

Some layers behave differently during training, such as:

- Dropout
- Batch Normalization

### model.eval()

```python
model.eval()
```

Sets the model to evaluation mode.

This changes the behavior of certain layers during evaluation.

---

## 8. torch.no_grad()

```python
with torch.no_grad():
```

Disables gradient tracking inside this block.

During validation, we generally do not need to calculate gradients because we are evaluating the model rather than updating its parameters.

This saves memory and computation.

---

## 9. Important Difference

| Training | Validation |
|---|---|
| Model learns | Model is evaluated |
| Parameters are updated | Parameters are not updated |
| Gradients are calculated | Gradients are not needed |
| `model.train()` | `model.eval()` |
| Usually shuffled | Usually not shuffled |
| `loss.backward()` | No backward pass |

---

## 10. Summary

- Training data is used to teach the model.
- Validation data is used to evaluate the model during development.
- `random_split()` can divide a dataset.
- Separate DataLoaders can be created for training and validation.
- `model.train()` sets training mode.
- `model.eval()` sets evaluation mode.
- `torch.no_grad()` disables gradient tracking.
- Validation data is not used to update the model's parameters.
