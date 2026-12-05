# Cosine Decay — Calculation and Code

## 1. What Does It Do?

Cosine Decay gradually lowers the learning rate from a starting value to a smaller value, following a smooth curve.

For this example:

- Starting learning rate: `0.1`
- Minimum learning rate: `0`
- Total training period: `4` epochs

## 2. Calculation

The formula is:

`lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * t / T_max))`

Where:

- `max_lr`: starting learning rate
- `min_lr`: minimum learning rate
- `t`: current scheduler step
- `T_max`: total number of scheduler steps in the cosine cycle
- `cos`: cosine function
- `pi`: approximately `3.14159`

For our example:

`max_lr = 0.1`
`min_lr = 0`
`T_max = 4`

### At the start: t = 0

`lr = 0 + 0.5 * (0.1 - 0) * (1 + cos(0))`

`cos(0) = 1`

`lr = 0.05 * 2 = 0.1`

### Halfway: t = 2

`lr = 0 + 0.5 * 0.1 * (1 + cos(pi * 2 / 4))`

`cos(pi / 2) = 0`

`lr = 0.05 * 1 = 0.05`

### At the end: t = 4

`lr = 0 + 0.5 * 0.1 * (1 + cos(pi))`

`cos(pi) = -1`

`lr = 0.05 * 0 = 0`

## 3. Learning-Rate Values

| Scheduler step | Calculation result | Learning rate |
|---|---|---:|
| 0 | Start | 0.10000 |
| 1 | Cosine formula | 0.08536 |
| 2 | Cosine formula | 0.05000 |
| 3 | Cosine formula | 0.01464 |
| 4 | End of schedule | 0.00000 |

The learning rate decreases smoothly rather than dropping suddenly.

## 4. Scratch Python Code

```python
import math

max_lr = 0.1
min_lr = 0.0
T_max = 4

for t in range(T_max + 1):
    lr = min_lr + 0.5 * (max_lr - min_lr) * (
        1 + math.cos(math.pi * t / T_max)
    )

    print(t, round(lr, 5))
```

Output:

```text
0 0.1
1 0.08536
2 0.05
3 0.01464
4 0.0
```

## 5. PyTorch Code

```python
import torch

model = torch.nn.Linear(2, 1)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=4,
    eta_min=0.0
)

for epoch in range(4):
    # Train the model here.
    # optimizer.step() updates the model's weights.

    scheduler.step()

    print(optimizer.param_groups[0]["lr"])
```

- `T_max=4`: the cosine schedule reaches its minimum after 4 scheduler steps.
- `eta_min=0.0`: the minimum learning rate is zero.
- `scheduler.step()`: advances the schedule.

In this example, call `scheduler.step()` once per epoch, so the learning rate changes once per epoch.

## 6. What to Remember

- Cosine Decay lowers the learning rate smoothly using a cosine-shaped curve.
- `T_max` controls how many scheduler steps it takes to reach the minimum.
- `eta_min` sets the minimum learning rate.
- The learning rate does not depend on whether the loss improves or stalls; it follows the planned schedule.

**Memory line:** Cosine Decay smoothly lowers LR from its starting value toward `eta_min` over `T_max` scheduler steps.