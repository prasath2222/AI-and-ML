# 10. Mini Batch Training

## 1. What is Mini-Batch Training?

Mini-batch training is a training approach where the training dataset is divided into smaller groups of samples called mini-batches.

The model processes one mini-batch at a time and updates its parameters after processing each mini-batch.

---

## 2. Batch Size

Batch size defines how many samples the model processes together in one training iteration.

For example, if a dataset contains 100 samples and the batch size is 10, the dataset is divided into 10 batches.

Each batch contains 10 samples.

---

## 3. Full-Batch Training vs Mini-Batch Training

| Training Method | Description |
|---|---|
| Full-batch training | Processes the entire training dataset in one iteration |
| Mini-batch training | Processes a smaller group of samples in each iteration |
| Single-sample training | Processes one sample in each iteration |

---

## 4. Example Dataset

```python id="2c2c2m"
import torch

X = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0]
])

y = torch.tensor([
    [5.0],
    [7.0],
    [9.0],
    [11.0],
    [13.0]
])
```

This dataset contains 5 samples.

---

## 5. TensorDataset

`TensorDataset` combines tensors into a dataset where corresponding elements are treated as individual samples.

```python id="klyzcv"
from torch.utils.data import TensorDataset

dataset = TensorDataset(X, y)
```

Each sample contains its corresponding input and target.

---

## 6. DataLoader

`DataLoader` loads samples from a dataset in batches.

```python id="c5e6da"
from torch.utils.data import DataLoader

dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
```

### Parameters

| Parameter | Purpose |
|---|---|
| `dataset` | Dataset containing samples |
| `batch_size=2` | Processes 2 samples per batch |
| `shuffle=True` | Randomizes sample order when creating batches |

---

## 7. Iterating Through Batches

```python id="25xmpy"
for batch_X, batch_y in dataloader:

    print(batch_X)
    print(batch_y)
```

Each iteration retrieves one batch of inputs and corresponding targets.

The batch sizes can be smaller for the final batch if the dataset size is not divisible by the batch size and `drop_last=True` is not used.

---

## 8. Complete Mini-Batch Training

```python id="evn7pu"
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

X = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0]
])

y = torch.tensor([
    [5.0],
    [7.0],
    [9.0],
    [11.0],
    [13.0]
])

dataset = TensorDataset(X, y)

dataloader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

model = nn.Sequential(
    nn.Linear(1, 4),
    nn.ReLU(),
    nn.Linear(4, 1)
)

loss_function = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

for epoch in range(100):

    for batch_X, batch_y in dataloader:

        optimizer.zero_grad()

        prediction = model(batch_X)

        loss = loss_function(prediction, batch_y)

        loss.backward()

        optimizer.step()
```

---

## 9. How the Training Loop Works

### Step 1: Dataset

The dataset contains all training samples.

### Step 2: DataLoader

The DataLoader divides the dataset into mini-batches.

### Step 3: Batch Iteration

The inner loop retrieves one mini-batch at a time.

### Step 4: Forward Pass

The model generates predictions for the current mini-batch.

### Step 5: Loss Calculation

The loss function compares predictions with the corresponding targets.

### Step 6: Backpropagation

`loss.backward()` calculates gradients.

### Step 7: Parameter Update

`optimizer.step()` updates model parameters.

The process repeats for each mini-batch.

---

## 10. Batch Size and Parameter Updates

In the example:

- Total samples: 5
- Batch size: 2
- Batches per epoch: 3

The batches contain:

- Batch 1: 2 samples
- Batch 2: 2 samples
- Batch 3: 1 sample

Therefore, one epoch performs 3 parameter updates.

With 100 epochs, the training loop performs 300 parameter updates, assuming the DataLoader produces 3 batches every epoch.

---

## 11. Summary

- Mini-batch training divides a dataset into smaller groups of samples.
- Batch size defines the number of samples processed in one iteration.
- `TensorDataset` combines input and target tensors into a dataset.
- `DataLoader` loads data in batches.
- `shuffle=True` randomizes the order of samples when creating batches.
- The model performs a parameter update for each mini-batch.
- An epoch processes all mini-batches in the training dataset.
- The number of parameter updates per epoch depends on the number of batches.
