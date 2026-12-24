# Warmup + Cosine Learning Rate — From Zero

## 1. What are we trying to do?

A model learns by making updates.

The learning rate (`lr`) controls how big each update is:

- Bigger learning rate: bigger changes.
- Smaller learning rate: smaller changes.

Warmup + cosine learning rate uses two stages:

1. Warmup: slowly increase the learning rate.
2. Cosine decay: smoothly decrease the learning rate.

The learning rate follows this pattern:

    small → increase → maximum → gradually decrease → minimum


## 2. Example values

We will use these values:

    start_lr = 0.001
    max_lr   = 0.1
    min_lr   = 0.01

    warmup_steps = 2
    total_steps  = 6

Meaning:

    Start at 0.001.
    Increase to 0.1 during warmup.
    Then decrease to 0.01 using cosine decay.

The 6 total steps include both warmup and cosine decay.

So:

    warmup steps = 2
    cosine steps = 6 - 2 = 4


## 3. The two stages

Stage 1 — Warmup:

    0.001 → 0.0505 → 0.1

Stage 2 — Cosine decay:

    0.1 → 0.0868 → 0.055 → 0.0232 → 0.01

Full pattern:

    0.001 → 0.0505 → 0.1 → 0.0868 → 0.055 → 0.0232 → 0.01


## 4. Warmup calculation

During warmup, we increase the learning rate evenly.

We chose:

    start_lr = 0.001
    max_lr   = 0.1
    warmup_steps = 2

First calculate the gap:

    max_lr - start_lr
    0.1 - 0.001 = 0.099

There are 2 warmup steps.

So the increase per step is:

    0.099 / 2 = 0.0495

Now calculate each warmup step.

Step 0 — Starting value:

    lr = 0.001

Step 1 — Add one increase:

    lr = 0.001 + 0.0495
    lr = 0.0505

Step 2 — Add another increase:

    lr = 0.0505 + 0.0495
    lr = 0.1

Warmup is finished.

The learning rate has reached max_lr.


## 5. Warmup formula

A simple linear warmup formula is:

    lr = start_lr + (max_lr - start_lr) * (t / warmup_steps)

Here:

    start_lr
        The learning rate at the beginning.

    max_lr
        The learning rate warmup is trying to reach.

    t
        The current warmup step.

    warmup_steps
        How many steps warmup lasts.

    t / warmup_steps
        How much of warmup has passed.

Using our example:

    start_lr = 0.001
    max_lr = 0.1
    warmup_steps = 2

At t = 1:

    lr = 0.001 + (0.1 - 0.001) * (1 / 2)

    lr = 0.001 + 0.099 * 0.5

    lr = 0.001 + 0.0495

    lr = 0.0505

At t = 2:

    lr = 0.001 + (0.1 - 0.001) * (2 / 2)

    lr = 0.001 + 0.099 * 1

    lr = 0.1


## 6. Why does warmup increase evenly?

The formula uses:

    t / warmup_steps

For 2 warmup steps:

    t = 0: 0 / 2 = 0
    t = 1: 1 / 2 = 0.5
    t = 2: 2 / 2 = 1

These mean:

    0     = 0% of warmup completed
    0.5   = 50% completed
    1     = 100% completed

The formula uses this progress to move from start_lr to max_lr.

This is called linear warmup because the increase is even.


## 7. Cosine decay begins after warmup

Warmup has reached:

    lr = 0.1

Now cosine decay begins.

The cosine stage lasts:

    total_steps - warmup_steps

    6 - 2 = 4 cosine steps

For cosine decay, we use:

    max_lr = 0.1
    min_lr = 0.01
    T_max = 4

Important:

    T_max is 4 for the cosine stage.

It is not 6 here because 2 of the 6 steps were used for warmup.


## 8. Cosine decay formula

The cosine decay formula is:

    lr = min_lr + 0.5 * (max_lr - min_lr)
         * (1 + cos(pi * t / T_max))

For our example:

    lr = 0.01 + 0.5 * (0.1 - 0.01)
         * (1 + cos(pi * t / 4))

Here, t means the current step inside the cosine stage.

It starts at:

    t = 0

It ends at:

    t = 4


## 9. Calculate cosine step 0

At the beginning of cosine decay:

    t = 0
    T_max = 4

Put the numbers into the formula:

    lr = 0.01 + 0.5 * (0.1 - 0.01)
         * (1 + cos(3.14 * 0 / 4))

Calculate the angle:

    3.14 * 0 / 4 = 0

Calculate cosine:

    cos(0) = 1

Add 1:

    1 + 1 = 2

Multiply by 0.5:

    0.5 * 2 = 1

Calculate the learning-rate gap:

    0.1 - 0.01 = 0.09

Multiply by the gap:

    1 * 0.09 = 0.09

Add min_lr:

    0.01 + 0.09 = 0.1

So:

    cosine step 0: lr = 0.1

This matches the value warmup reached.


## 10. Calculate cosine step 1

At cosine step 1:

    t = 1
    T_max = 4

Start with the formula:

    lr = 0.01 + 0.5 * (0.1 - 0.01)
         * (1 + cos(3.14 * 1 / 4))

Calculate the gap:

    0.1 - 0.01 = 0.09

Calculate the angle:

    3.14 * 1 / 4 = 0.785

Calculate cosine:

    cos(0.785) ≈ 0.7071

Add 1:

    1 + 0.7071 = 1.7071

Multiply by 0.5:

    0.5 * 1.7071 = 0.85355

Multiply by the gap:

    0.85355 * 0.09 ≈ 0.07682

Add min_lr:

    0.01 + 0.07682 ≈ 0.08682

So:

    cosine step 1: lr ≈ 0.0868


## 11. Calculate cosine step 2

At cosine step 2:

    t = 2
    T_max = 4

Put in the numbers:

    lr = 0.01 + 0.5 * 0.09
         * (1 + cos(3.14 * 2 / 4))

Calculate the angle:

    3.14 * 2 / 4 = 1.57

Calculate cosine:

    cos(1.57) ≈ 0

Add 1:

    1 + 0 = 1

Multiply by 0.5:

    0.5 * 1 = 0.5

Multiply by the gap:

    0.5 * 0.09 = 0.045

Add min_lr:

    0.01 + 0.045 = 0.055

So:

    cosine step 2: lr ≈ 0.055


## 12. Calculate cosine step 3

At cosine step 3:

    t = 3
    T_max = 4

Put in the numbers:

    lr = 0.01 + 0.5 * 0.09
         * (1 + cos(3.14 * 3 / 4))

Calculate the angle:

    3.14 * 3 / 4 = 2.355

Calculate cosine:

    cos(2.355) ≈ -0.7071

Add 1:

    1 + (-0.7071) = 0.2929

Multiply by 0.5:

    0.5 * 0.2929 = 0.14645

Multiply by the gap:

    0.14645 * 0.09 ≈ 0.01318

Add min_lr:

    0.01 + 0.01318 ≈ 0.02318

So:

    cosine step 3: lr ≈ 0.0232


## 13. Calculate cosine step 4

At the end of cosine decay:

    t = 4
    T_max = 4

Put in the numbers:

    lr = 0.01 + 0.5 * 0.09
         * (1 + cos(3.14 * 4 / 4))

Calculate the angle:

    3.14 * 4 / 4 = 3.14

Calculate cosine:

    cos(3.14) ≈ -1

Add 1:

    1 + (-1) = 0

Multiply by 0.5:

    0.5 * 0 = 0

Multiply by the gap:

    0 * 0.09 = 0

Add min_lr:

    0.01 + 0 = 0.01

So:

    cosine step 4: lr = 0.01

The minimum learning rate has been reached.


## 14. Full calculation table

We used:

    start_lr = 0.001
    max_lr = 0.1
    min_lr = 0.01

    warmup_steps = 2
    total_steps = 6
    cosine_steps = 4

The learning rate is:

    Step 0: 0.001
    Step 1: 0.0505
    Step 2: 0.1
    Step 3: 0.0868
    Step 4: 0.055
    Step 5: 0.0232
    Step 6: 0.01

The pattern is:

    Warmup:
        0.001 → 0.0505 → 0.1

    Cosine decay:
        0.1 → 0.0868 → 0.055 → 0.0232 → 0.01


## 15. What does each setting mean?

    start_lr
        The learning rate used at the beginning of warmup.

    max_lr
        The highest learning rate.
        Warmup increases toward this value.

    min_lr
        The lowest learning rate.
        Cosine decay decreases toward this value.

    warmup_steps
        How many steps are used to increase the learning rate.

    total_steps
        The total number of steps in the whole schedule.

    cosine_steps
        The number of steps left for cosine decay.

    cosine_steps = total_steps - warmup_steps

    t during warmup
        Counts warmup steps.

    t during cosine decay
        Counts steps inside the cosine stage.

    T_max
        The number of steps in the cosine stage.


## 16. Important: warmup step count and cosine step count

In this example:

    total_steps = 6
    warmup_steps = 2

Therefore:

    cosine_steps = 6 - 2 = 4

Do not use T_max = 6 for this example's cosine stage.

The first 2 steps are warmup.
Only the remaining 4 steps are cosine decay.


## 17. Simple Python calculation

    import math

    start_lr = 0.001
    max_lr = 0.1
    min_lr = 0.01

    warmup_steps = 2
    total_steps = 6
    cosine_steps = total_steps - warmup_steps

    for step in range(total_steps + 1):

        if step <= warmup_steps:
            # Warmup
            lr = start_lr + (max_lr - start_lr) * (
                step / warmup_steps
            )

        else:
            # Cosine decay
            t = step - warmup_steps

            lr = min_lr + 0.5 * (max_lr - min_lr) * (
                1 + math.cos(math.pi * t / cosine_steps)
            )

        print(step, lr)

The `if` chooses which stage to use:

    step <= warmup_steps
        Use warmup.

    step > warmup_steps
        Use cosine decay.

During cosine decay:

    t = step - warmup_steps

This changes the global training step into the step number inside the cosine stage.


## 18. Final meaning

Warmup cosine combines two learning-rate behaviors:

    Warmup:
        Increase the learning rate gradually.

    Cosine decay:
        Decrease the learning rate smoothly.

The warmup stage helps avoid starting training with a learning rate that is too large.

The cosine stage gradually reduces the learning rate so the model can make smaller updates later in training.

The whole schedule:

    small learning rate
        ↓
    warm up to max_lr
        ↓
    cosine decrease
        ↓
    reach min_lr
