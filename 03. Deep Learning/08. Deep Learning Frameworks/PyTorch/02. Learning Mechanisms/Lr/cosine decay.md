# Cosine Learning Rate Decay — From Zero

## 1. What are we trying to do?

A model learns by making updates.

The learning rate (`lr`) controls how big each update is:

- Bigger learning rate: the model makes bigger changes.
- Smaller learning rate: the model makes smaller changes.

Cosine decay gradually lowers the learning rate from a starting value to a chosen minimum.

Example:

    max_lr = 0.1
    min_lr = 0.01

We want the learning rate to go:

    0.1 → gradually smaller → 0.01

The formula calculates the learning rate for the current scheduler step.

---

## 2. The full formula

    lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * t / T_max))

We will understand each part using this example:

    max_lr = 0.1
    min_lr = 0.01
    T_max = 10

Assume the scheduler is called once after every model update.

---

## 3. What is t?

`t` means the current scheduler step.

It changes as training progresses:

    t = 0, 1, 2, 3, 4, ... 10

`t` is not automatically an epoch.

It depends on how often we call the scheduler:

- Call it once per epoch → `t` counts epochs.
- Call it after every batch update → `t` counts batch updates.

`T_max` is the total number of scheduler steps planned for the cosine decrease.

---

## 4. Why do we divide t by T_max?

The formula contains:

    t / T_max

This tells us what fraction of the planned decrease is completed.

We chose:

    T_max = 10

Examples:

    t = 0:   0 / 10 = 0
    t = 1:   1 / 10 = 0.1
    t = 5:   5 / 10 = 0.5
    t = 10: 10 / 10 = 1

Think of it as progress:

    0     = just started
    0.5   = halfway
    1     = reached the planned end

We are not changing T_max. It stays 10.
`t` changes as training moves forward.

---

## 5. Why multiply that progress by pi?

The formula next does:

    pi * t / T_max

`pi` is approximately:

    pi = 3.14

Cosine works with an angle. Multiplying the progress by pi makes the angle move from 0 to about 3.14.

Using T_max = 10:

    t = 0:
    3.14 * (0 / 10) = 0

    t = 5:
    3.14 * (5 / 10) = 1.57

    t = 10:
    3.14 * (10 / 10) = 3.14

So the angle moves like this:

    0 → 1.57 → 3.14

These are particular values, not random values.

---

## 6. What does cos(...) do?

Now we give those angles to cosine.

    cos(0)    =  1
    cos(1.57) ≈  0
    cos(3.14) ≈ -1

So cosine gives us:

    1 → 0 → -1

You do not calculate cosine using ordinary multiplication or division.
A calculator or computer calculates it.

In this formula, cosine is used because it creates a smooth change between these values.

---

## 7. Why do we add 1?

The cosine results are:

    1, 0, -1

But we want a value that starts at 2 and ends at 0.

So we add 1 to each result:

    1 + 1  = 2
    0 + 1  = 1
    -1 + 1 = 0

Now we have:

    2 → 1 → 0

That is what this part does:

    1 + cos(pi * t / T_max)

---

## 8. Why multiply by 0.5?

We currently have:

    2 → 1 → 0

But we need:

    1 → 0.5 → 0

Multiplying by 0.5 means taking half:

    2 * 0.5 = 1
    1 * 0.5 = 0.5
    0 * 0.5 = 0

So this whole part:

    0.5 * (1 + cos(pi * t / T_max))

creates a value that goes:

    1 → 0.5 → 0

Important:
We add 1 first, then multiply by 0.5.
We do not add 0.5.

---

## 9. Why multiply by (max_lr - min_lr)?

Our example is:

    max_lr = 0.1
    min_lr = 0.01

First calculate the gap between them:

    max_lr - min_lr
    0.1 - 0.01 = 0.09

The gap is 0.09.

The changing value from the previous part tells us what portion of this gap to use.

At the start:

    1 * 0.09 = 0.09

Halfway:

    0.5 * 0.09 = 0.045

At the end:

    0 * 0.09 = 0

These results are the amount ABOVE the minimum learning rate.

They are not yet the final learning rates.

---

## 10. Why add min_lr?

We calculated the amount above the minimum.

Now we add the minimum to get the actual learning rate.

Our minimum is:

    min_lr = 0.01

At the start:

    0.01 + 0.09 = 0.1

Halfway:

    0.01 + 0.045 = 0.055

At the end:

    0.01 + 0 = 0.01

So the learning rate goes:

    0.1 → 0.055 → 0.01

That is why the formula starts with:

    min_lr + ...

Adding `min_lr` makes the final value finish at the minimum we chose.

---

## 11. Calculate the entire formula at t = 5

We chose:

    max_lr = 0.1
    min_lr = 0.01
    T_max = 10
    t = 5

Start with the formula:

    lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * t / T_max))

Step 1: Put in the numbers.

    lr = 0.01 + 0.5 * (0.1 - 0.01) * (1 + cos(3.14 * 5 / 10))

Step 2: Calculate the gap.

    0.1 - 0.01 = 0.09

    lr = 0.01 + 0.5 * 0.09 * (1 + cos(3.14 * 5 / 10))

Step 3: Calculate the angle.

    3.14 * 5 / 10 = 1.57

    lr = 0.01 + 0.5 * 0.09 * (1 + cos(1.57))

Step 4: Calculate cosine.

    cos(1.57) ≈ 0

    lr ≈ 0.01 + 0.5 * 0.09 * (1 + 0)

Step 5: Add 1.

    1 + 0 = 1

    lr ≈ 0.01 + 0.5 * 0.09 * 1

Step 6: Multiply by 0.5.

    0.5 * 1 = 0.5

    lr ≈ 0.01 + 0.5 * 0.09

Step 7: Multiply by the gap.

    0.5 * 0.09 = 0.045

    lr ≈ 0.01 + 0.045

Step 8: Add the minimum.

    lr ≈ 0.055

At t = 5, the learning rate is approximately 0.055.

---

## 12. What happens at the start, halfway, and end?

Using:

    max_lr = 0.1
    min_lr = 0.01
    T_max = 10

At t = 0:

    lr = 0.1

At t = 5:

    lr ≈ 0.055

At t = 10:

    lr = 0.01

The schedule moves from the maximum to the minimum over 10 scheduler steps.

---

## 13. Does T_max have to equal the number of epochs?

No.

T_max must match how many scheduler calls you want the decrease to span.

Example A: scheduler called once per epoch

    Training = 100 epochs
    T_max = 100

The decrease spans 100 epochs.

Example B: scheduler called after every batch update

    Training = 100 epochs
    12 updates per epoch
    Total updates = 100 * 12 = 1200
    T_max = 1200

The decrease spans 1200 scheduler steps.

---

## 14. Your row and batch examples

Example A: 12 rows, SGD, one row per update

    12 rows
    12 updates per epoch

If the scheduler is called after every update:

    T_max = 10

The cosine schedule reaches its planned minimum after 10 scheduler steps.
It does not mean 10 epochs.

Example B: 20 rows, batch size 10

    20 rows
    Batch size = 10
    2 batches per epoch
    2 updates per epoch

If training lasts 20 epochs:

    2 updates * 20 epochs = 40 updates

If the scheduler is called once per epoch:

    T_max = 10

The decrease spans 10 epochs.

If the scheduler is called after every batch update:

    T_max = 40

The decrease spans all 40 updates.

Batch size tells us how many rows are used for one update.
T_max tells us how many scheduler calls the cosine decrease spans.
They are different settings.

---

## 15. Important correction: what happens after T_max?

Do not assume every cosine scheduler automatically stays at min_lr after T_max.

For PyTorch's CosineAnnealingLR, the schedule is calculated from its formula. If you keep stepping past T_max, it can start increasing again; it is not automatically a permanent minimum plateau.

So normally choose T_max to match the intended duration of the cosine schedule.

If you want it to reach the minimum and then stay there, you need to stop the schedule at that point or use a schedule designed to hold the minimum.

---

## 16. Scratch Python code

This code calculates cosine decay without PyTorch.

    import math

    max_lr = 0.1
    min_lr = 0.01
    T_max = 10

    for t in range(T_max + 1):
        lr = min_lr + 0.5 * (max_lr - min_lr) * (
            1 + math.cos(math.pi * t / T_max)
        )

        print(t, lr)

What each part means:

    math.pi
    The number pi, approximately 3.14.

    math.cos(...)
    Calculates cosine.

    t
    The current schedule step.

    T_max
    How many schedule steps the decrease spans.

The loop tries t = 0, 1, 2, ... 10 and calculates the learning rate each time.

---

## 17. PyTorch example: scheduler once per epoch

    import torch

    model = MyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=100,
        eta_min=0.01
    )

    for epoch in range(100):
        for inputs, targets in train_loader:
            optimizer.zero_grad()

            predictions = model(inputs)
            loss = loss_function(predictions, targets)

            loss.backward()
            optimizer.step()

        scheduler.step()

Here:

    T_max = 100

The scheduler is called once after each epoch, so its steps count epochs.

The learning rate decreases across the 100 epochs.

`eta_min=0.01` is PyTorch's name for the minimum learning rate.

---

## 18. PyTorch example: scheduler once per batch update

    import torch

    model = MyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=1200,
        eta_min=0.01
    )

    for epoch in range(100):
        for inputs, targets in train_loader:
            optimizer.zero_grad()

            predictions = model(inputs)
            loss = loss_function(predictions, targets)

            loss.backward()
            optimizer.step()

            scheduler.step()

Here:

    T_max = 1200

The scheduler is called after every batch update.
If there are 12 updates per epoch and 100 epochs:

    12 * 100 = 1200 scheduler steps

So T_max is 1200, not 100.

---

## 19. Final meaning of every part

    lr
    The learning rate calculated for the current scheduler step.

    min_lr
    The lowest learning rate chosen for the schedule.

    max_lr
    The highest learning rate at the start.

    t
    The current scheduler step.

    T_max
    How many scheduler steps the cosine decrease spans.

    t / T_max
    How much of the planned schedule has passed.

    pi * t / T_max
    Turns that progress into the angle used by cosine.

    cos(...)
    Produces the smooth changing value.

    1 + cos(...)
    Changes cosine's values from 1, 0, -1 into 2, 1, 0.

    0.5 * (...)
    Changes 2, 1, 0 into 1, 0.5, 0.

    max_lr - min_lr
    The gap between the highest and lowest learning rates.

    * (max_lr - min_lr)
    Scales the changing value to fit that learning-rate gap.

    + min_lr
    Adds the minimum back, giving the actual learning rate.

The whole formula makes the learning rate start at max_lr, smoothly decrease, and reach min_lr at the end of the planned cosine schedule.
