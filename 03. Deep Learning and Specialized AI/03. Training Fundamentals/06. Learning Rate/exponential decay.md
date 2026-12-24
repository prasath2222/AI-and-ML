# Exponential Decay Learning Rate

## 1. What is Exponential Decay?

Exponential Decay is a learning-rate schedule that reduces the learning rate by the same **percentage** after every scheduler step.

For example, if the learning rate is reduced by 10% each time:

- Start: `0.1`
- After 1 step: `0.09`
- After 2 steps: `0.081`
- After 3 steps: `0.0729`

The amount subtracted gets smaller, but the percentage reduction stays the same.

## 2. The Formula

`new_lr = current_lr × gamma`

- `current_lr`: the learning rate before the scheduler step
- `gamma`: the multiplier that controls the reduction
- `new_lr`: the learning rate after the scheduler step

If `gamma = 0.9`, the learning rate keeps 90% of its current value, meaning it decreases by 10%.

## 3. Calculation Example

Given:

- Initial learning rate: `0.1`
- `gamma = 0.9`
- Call the scheduler once at the end of each epoch

| Epoch | Calculation | Learning Rate |
|---|---|---:|
| Start | — | 0.10000 |
| 1 | `0.1 × 0.9` | 0.09000 |
| 2 | `0.09 × 0.9` | 0.08100 |
| 3 | `0.081 × 0.9` | 0.07290 |
| 4 | `0.0729 × 0.9` | 0.06561 |

**Remember:** Exponential Decay reduces the learning rate every time `scheduler.step()` is called.

## 4. Scratch Python Example

~~~python
lr = 0.1
gamma = 0.9

for epoch in range(4):
    lr = lr * gamma
    print(lr)
~~~

Output:

~~~text
0.09
0.081
0.0729
0.06561
~~~

## 5. PyTorch Example

~~~python
import torch

model = torch.nn.Linear(2, 1)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1
)

scheduler = torch.optim.lr_scheduler.ExponentialLR(
    optimizer,
    gamma=0.9
)

for epoch in range(4):
    # Train the model here.
    # optimizer.step() updates the model's weights.

    scheduler.step()  # Reduces the learning rate.

    print(optimizer.param_groups[0]["lr"])
~~~

In this example, `scheduler.step()` is called once at the end of each epoch, so the learning rate decreases once per epoch.

## 6. Difference: Exponential Decay vs Step Decay

Both schedules reduce the learning rate. The main difference is **when** they reduce it.

| Exponential Decay | Step Decay |
|---|---|
| Reduces the learning rate at every scheduler step. | Reduces it only after a specified number of scheduler steps. |
| Uses `gamma`. | Uses `gamma` and `step_size`. |
| Example: `ExponentialLR(gamma=0.9)` | Example: `StepLR(step_size=3, gamma=0.9)` |

### Example: Both start at `0.1` and use `gamma=0.9`

Assume the scheduler is called once at the end of each epoch.

**Exponential Decay**

~~~python
scheduler = torch.optim.lr_scheduler.ExponentialLR(
    optimizer,
    gamma=0.9
)
~~~

Learning rate:

| Epoch | Learning Rate |
|---|---:|
| Start | 0.10000 |
| 1 | 0.09000 |
| 2 | 0.08100 |
| 3 | 0.07290 |
| 4 | 0.06561 |

**Step Decay**

~~~python
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=3,
    gamma=0.9
)
~~~

Learning rate:

| Epoch | Learning Rate |
|---|---:|
| Start | 0.10000 |
| 1 | 0.10000 |
| 2 | 0.10000 |
| 3 | 0.09000 |
| 4 | 0.09000 |
| 5 | 0.09000 |
| 6 | 0.08100 |

## 7. Important Difference to Remember

- **Exponential Decay:** `gamma` is applied at every scheduler step.
- **Step Decay:** `gamma` is applied every `step_size` scheduler steps.
- If `StepLR` uses `step_size=1` and the same `gamma`, its learning-rate sequence is the same as `ExponentialLR`, when both schedulers are stepped at the same time.

## 8. Do Not Confuse These Two Steps

- `optimizer.step()` updates the model's weights.
- `scheduler.step()` updates the learning rate according to the schedule.

In the examples above, the scheduler is called once at the end of each epoch.

## Final Memory Line

**Exponential Decay = multiply the learning rate by `gamma` at every scheduler step.**

**Step Decay = multiply it by `gamma` every `step_size` scheduler steps.**