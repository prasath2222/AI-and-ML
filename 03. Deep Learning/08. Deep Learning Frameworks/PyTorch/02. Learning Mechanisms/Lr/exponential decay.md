# Exponential Decay — Learning Rate Scheduling

## 1. Rule

Exponential Decay reduces the learning rate by multiplying it by `gamma` **every time we call `scheduler.step()`**.

- `initial_lr`: starting learning rate
- `gamma`: multiplier used to reduce the LR
- `scheduler.step()`: tells the scheduler to apply its next LR change

For our examples, we call `scheduler.step()` **once at the end of each epoch**. Therefore, the LR reduces once per epoch.

## 2. Calculation by Hand

Choose:

- Starting LR = `0.1`
- `gamma = 0.9`
- Scheduler called once per epoch

The rule is:

`New LR = Current LR × gamma`

### Before training

`LR = 0.1`

### End of epoch 1

`New LR = 0.1 × 0.9`

`New LR = 0.09`

Epoch 2 uses `0.09`.

### End of epoch 2

`New LR = 0.09 × 0.9`

`New LR = 0.081`

Epoch 3 uses `0.081`.

### End of epoch 3

`New LR = 0.081 × 0.9`

`New LR = 0.0729`

Epoch 4 uses `0.0729`.

## 3. LR Table

| Epoch | LR used during epoch | LR after scheduler.step() |
|---|---:|---:|
| 1 | 0.1 | 0.09 |
| 2 | 0.09 | 0.081 |
| 3 | 0.081 | 0.0729 |
| 4 | 0.0729 | 0.06561 |
| 5 | 0.06561 | 0.059049 |

The LR remains the same throughout one epoch. It changes at the end of the epoch, so the new LR is used in the next epoch.

## 4. Formula

`LR = initial_lr × gamma ** number_of_scheduler_steps`

Example: Find the LR after 3 scheduler steps.

`initial_lr = 0.1`
`gamma = 0.9`
`number_of_scheduler_steps = 3`

`LR = 0.1 × 0.9 ** 3`

`LR = 0.1 × 0.729`

`LR = 0.0729`

Because we call the scheduler once per epoch, 3 scheduler steps means 3 completed epochs.

## 5. Scratch Python — Calculate the LR

    initial_lr = 0.1
    gamma = 0.9

    lr = initial_lr

    for epoch in range(1, 6):
        print(f"Epoch {epoch}: LR used = {lr}")

        # End of epoch: reduce LR for the next epoch
        lr = lr * gamma

### What happens

- At the start, `lr` is `0.1`.
- The loop prints the LR used in the current epoch.
- `lr = lr * gamma` reduces it.
- The next loop iteration uses the reduced LR.

Output:

    Epoch 1: LR used = 0.1
    Epoch 2: LR used = 0.09
    Epoch 3: LR used = 0.081
    Epoch 4: LR used = 0.0729
    Epoch 5: LR used = 0.06561

## 6. Scratch Python — Calculate Using the Formula

    initial_lr = 0.1
    gamma = 0.9

    for epoch in range(1, 6):
        number_of_scheduler_steps = epoch - 1

        lr = initial_lr * (
            gamma ** number_of_scheduler_steps
        )

        print(f"Epoch {epoch}: LR = {lr}")

Here, `epoch - 1` is used because:

- Epoch 1 begins before any scheduler step.
- Epoch 2 begins after 1 scheduler step.
- Epoch 3 begins after 2 scheduler steps.
- Epoch 4 begins after 3 scheduler steps.

## 7. PyTorch — Create ExponentialLR

    import torch
    import torch.nn as nn
    import torch.optim as optim

    model = nn.Linear(1, 1)

    optimizer = optim.SGD(
        model.parameters(),
        lr=0.1
    )

    scheduler = optim.lr_scheduler.ExponentialLR(
        optimizer,
        gamma=0.9
    )

### Meaning

- `lr=0.1`: starting learning rate
- `ExponentialLR`: PyTorch's exponential-decay scheduler
- `gamma=0.9`: multiply the LR by `0.9` at each scheduler step

## 8. PyTorch — Training Loop

    for epoch in range(1, 6):

        for mini_batch in train_loader:
            optimizer.zero_grad()

            predictions = model(mini_batch["x"])
            loss = criterion(predictions, mini_batch["y"])

            loss.backward()
            optimizer.step()

        # Called once after all mini-batches in this epoch
        scheduler.step()

### Order

For every mini-batch:

1. `optimizer.zero_grad()` clears old gradients.
2. The model makes predictions.
3. The loss is calculated.
4. `loss.backward()` calculates gradients.
5. `optimizer.step()` updates the model's weights.

After all mini-batches in the epoch:

6. `scheduler.step()` reduces the learning rate.
7. The next epoch uses the reduced LR.

## 9. Check the LR in PyTorch

    for epoch in range(1, 6):

        # Training over all mini-batches happens here

        print(
            "LR used in this epoch:",
            optimizer.param_groups[0]["lr"]
        )

        scheduler.step()

The printed LR is the LR for the epoch that just finished. `scheduler.step()` changes it for the next epoch.

## 10. Exponential Decay vs Step Decay

Both reduce the learning rate, but their rules differ.

### Exponential Decay

The LR is multiplied by `gamma` at every scheduler call.

Example: `gamma=0.5`, scheduler called once per epoch.

    Epoch 1 uses 0.1
    End of epoch 1: LR becomes 0.05

    Epoch 2 uses 0.05
    End of epoch 2: LR becomes 0.025

    Epoch 3 uses 0.025
    End of epoch 3: LR becomes 0.0125

### Step Decay

The LR is multiplied by `gamma` only after the chosen interval.

Example: `gamma=0.5`, `step_size=3`, scheduler called once per epoch.

    Epochs 1–3 use 0.1
    End of epoch 3: LR becomes 0.05

    Epochs 4–6 use 0.05
    End of epoch 6: LR becomes 0.025

**Difference:**
- Exponential Decay: reduce at every scheduler call.
- Step Decay: reduce after every chosen number of scheduler calls.

## 11. What If We Call the Scheduler After Every Mini-Batch?

The scheduler reduces the LR each time it is called.

If we put `scheduler.step()` inside the mini-batch loop, Exponential Decay reduces the LR after every mini-batch.

If we put it after the mini-batch loop, it reduces the LR once per epoch.

The location of `scheduler.step()` determines how often the LR changes.

## 12. Remember

- Exponential Decay multiplies the current LR by `gamma`.
- The LR changes each time `scheduler.step()` is called.
- In our example, the scheduler is called once per epoch.
- `optimizer.step()` updates model weights.
- `scheduler.step()` updates the learning rate.
- Exponential Decay does not use a `step_size` argument.
- Step Decay uses `step_size` to decide how many scheduler calls to wait before reducing the LR.