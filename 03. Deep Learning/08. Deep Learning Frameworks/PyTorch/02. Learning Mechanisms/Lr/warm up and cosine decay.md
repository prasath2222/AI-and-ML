# Warm-up + Cosine Decay

## 1. What is it?

Warm-up + Cosine Decay is a learning-rate schedule with two stages:

1. **Warm-up:** gradually increase the learning rate at the beginning of training.
2. **Cosine Decay:** after warm-up, gradually decrease the learning rate.

The learning rate first rises, reaches its maximum, and then smoothly falls toward a chosen minimum.

## 2. Why use it?

The learning rate controls how large the model's parameter updates are during training.

- A large learning rate makes larger updates.
- A small learning rate makes smaller updates.

Starting immediately with a large learning rate can make training unstable in some deep-learning setups. Keeping it large throughout training can also make it harder for the model to settle.

Warm-up starts with smaller updates. Cosine decay gradually makes the updates smaller later in training.

## 3. Stage One: Warm-up

Warm-up means starting with a small learning rate and gradually increasing it.

Example: maximum learning rate is 0.001, and warm-up lasts 4 steps.

| Training step | Learning rate |
|---:|---:|
| 1 | 0.00025 |
| 2 | 0.00050 |
| 3 | 0.00075 |
| 4 | 0.00100 |

The learning rate does not jump straight to 0.001. It gradually rises toward it.

### What is happening to the model?

The model is training during warm-up. It is not waiting or doing nothing.

Its updates are simply smaller at first, then gradually become larger.

### Warm-up's purpose

To avoid immediately starting training with the full learning rate.

## 4. Stage Two: Cosine Decay

After warm-up reaches the maximum learning rate, cosine decay begins.

Cosine decay gradually reduces the learning rate toward a chosen minimum.

Example:

- Maximum learning rate: 0.001
- Minimum learning rate: 0.0001

| Training step | Learning rate |
|---:|---:|
| 4 | 0.00100 |
| 5 | 0.00096 |
| 6 | 0.00085 |
| 7 | 0.00069 |
| 8 | 0.00050 |
| 9 | 0.00031 |
| 10 | 0.00015 |
| 11 | 0.00010 |

These are illustrative values showing the pattern, not exact values for every scheduler implementation.

### Why is it called cosine decay?

The learning rate follows a smooth, cosine-shaped curve.

- At first, it decreases gently.
- Around the middle, it decreases more quickly.
- Near the end, it slows down as it approaches the minimum.

It is not a straight-line decrease.

### Cosine decay's purpose

To gradually reduce the size of the model's updates as training progresses.

## 5. How the two stages work together

Imagine training for 100 steps:

- Steps 1–10: warm-up
- Steps 11–100: cosine decay

The learning rate follows this pattern:

Learning rate
    ^
    |                 maximum LR
    |               /\
    |              /  \
    |             /    \
    |            /      \
    |           /        \
    |          /          \__
    |         /               \__
    |________/_____________________> Training steps
         Warm-up       Cosine decay

The first stage increases the learning rate.
The second stage decreases it.

## 6. Numerical example

Suppose:

- Maximum learning rate: 0.001
- Minimum learning rate: 0.0001
- Total training steps: 100
- Warm-up steps: 10

### During warm-up

The learning rate gradually increases toward 0.001.

Step 1  -> 0.0001
Step 2  -> 0.0002
Step 3  -> 0.0003
...
Step 10 -> 0.0010

This is an illustrative linear warm-up.

### During cosine decay

After warm-up, the learning rate gradually falls from 0.001 toward 0.0001.

Step 10  -> 0.0010
Step 25  -> lower than 0.0010
Step 50  -> around the middle of the range
Step 75  -> closer to the minimum
Step 100 -> 0.0001

The exact values depend on the scheduler and how its steps are counted.

## 7. What controls the schedule?

| Setting | Meaning |
|---|---|
| Maximum learning rate | Highest learning rate reached after warm-up |
| Minimum learning rate | Lowest learning rate reached at the end of cosine decay |
| Warm-up steps | How long the learning rate takes to rise |
| Total training steps | Total number of scheduler steps planned |
| Cosine duration | Remaining steps after warm-up |

If total training is 100 steps and warm-up is 10 steps:

Cosine duration = 100 - 10 = 90 steps.

## 8. PyTorch example

This combines LinearLR for warm-up, CosineAnnealingLR for cosine decay, and SequentialLR to switch between them.

    import torch
    import torch.nn as nn

    model = nn.Linear(10, 1)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    warmup_steps = 10
    total_steps = 100

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_steps
    )

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=0.0001
    )

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_steps]
    )

    for step in range(total_steps):
        # Run the normal training step here:
        # calculate loss
        # loss.backward()
        # optimizer.step()

        optimizer.step()
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(step + 1, current_lr)

### Important settings

- lr=0.001: the optimizer's maximum/target learning rate.
- start_factor=0.1: warm-up begins at 10% of that learning rate.
- end_factor=1.0: warm-up rises to 100%.
- total_iters=10: warm-up lasts 10 scheduler steps.
- T_max=90: cosine decay lasts 90 scheduler steps.
- eta_min=0.0001: cosine decay's minimum learning rate.

The example shows scheduler structure. In a real training loop, calculate the loss, call loss.backward(), and call optimizer.step() as part of each training update.

## 9. Steps versus epochs

A **training step** usually means one optimizer update.

An **epoch** means one complete pass through the training dataset.

If scheduler.step() is called after every optimizer update, the schedule is measured in steps.

If scheduler.step() is called once per epoch, the schedule is measured in epochs.

The schedule's duration must match how often scheduler.step() is called.

## 10. Difference from ReduceLROnPlateau

Warm-up + Cosine Decay:
- follows a planned training schedule;
- does not wait for validation loss to stop improving;
- increases the learning rate first, then decreases it.

ReduceLROnPlateau:
- watches a metric such as validation loss;
- reduces the learning rate when that metric stops improving for the configured patience.

They are different scheduling approaches.

## 11. Common mistakes

### Mistake 1: Thinking warm-up decreases the learning rate

Incorrect. Warm-up increases the learning rate.

### Mistake 2: Thinking cosine decay starts at the small warm-up learning rate

Cosine decay normally begins after warm-up reaches the maximum learning rate.

### Mistake 3: Thinking cosine decay waits for validation loss

It does not. It follows its planned number of scheduler steps.

### Mistake 4: Confusing steps and epochs

A scheduler called every batch/update counts steps. A scheduler called every epoch counts epochs.

### Mistake 5: Giving the schedule the wrong total duration

If training is planned for 100 scheduler steps and warm-up uses 10, cosine decay should cover the remaining 90 steps in this example.

## 12. Final memory sentence

Warm-up + Cosine Decay = gradually increase the learning rate at the beginning, then smoothly decrease it for the rest of training.

Warm-up controls the beginning.
Cosine decay controls the later training period.