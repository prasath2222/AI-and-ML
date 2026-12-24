# Learning-Rate Scheduling — Detailed Notes, Calculations, Scratch Python, and PyTorch

## 1. First, what is the learning rate?

During training, the model has weights. The optimizer changes those weights to reduce the model’s error.

For simple Gradient Descent:

    new_weight = old_weight - learning_rate * gradient

The gradient tells us which direction to move and how strongly the error changes with the weight.

The learning rate controls how much of that gradient-based update is applied.

Example:

    old_weight = 10
    gradient = 4
    learning_rate = 0.1

    update = learning_rate * gradient
            = 0.1 * 4
            = 0.4

    new_weight = 10 - 0.4
               = 9.6

If the learning rate were 0.01:

    update = 0.01 * 4
            = 0.04

    new_weight = 10 - 0.04
               = 9.96

The learning rate does not directly say how many percentage points the weight changes. It scales the optimizer’s update.

For Momentum or Adam, the optimizer first uses its own calculations and memory to form an update. The learning rate scales that update.

---

## 2. What is learning-rate scheduling?

A learning-rate schedule is a rule for changing the learning rate during training.

Instead of keeping one learning rate for the entire training process, we may use different values at different stages.

Example:

    Start with learning_rate = 0.1

    Later:
        learning_rate = 0.05

    Later:
        learning_rate = 0.025

The learning rate changes according to a chosen schedule.

Important:

- Scheduling changes the learning rate.
- It does not directly set the weight.
- The optimizer still calculates gradients and updates weights.
- A schedule is a rule we choose and test, not a universal law.

---

## 3. What are epochs and steps?

An epoch means the model has processed the entire training dataset once.

Suppose the dataset has 100 rows.

If the model processes all 100 rows once, that is one epoch.

A training step usually means one optimizer update.

### Batch Gradient Descent

If the entire dataset is one batch:

    100 rows
        ↓
    calculate one batch gradient
        ↓
    optimizer updates weights once

That is one optimizer step per epoch.

### Mini-batch Gradient Descent

Suppose there are 100 rows and batch size is 20.

    100 rows / 20 rows per batch = 5 batches

The model performs 5 optimizer updates per epoch.

### SGD

If the model processes one row per batch:

    100 rows / 1 row per batch = 100 updates per epoch

So, an epoch is a full pass through the data, while a step is an optimizer update.

A schedule may change the learning rate by epoch or by optimizer step. We must know which one the schedule uses.

---

## 4. Why change the learning rate?

A learning rate that works well at the beginning may not work as well later.

### Larger learning rate

A larger learning rate creates larger updates, assuming the optimizer’s calculated update is the same.

Possible benefit:

- The model may make faster progress early in training.

Possible problem:

- Updates may jump around too much.
- The loss may fluctuate or increase.
- Training may become unstable.

### Smaller learning rate

A smaller learning rate creates smaller updates, assuming the optimizer’s calculated update is the same.

Possible benefit:

- The model can make more careful adjustments later.

Possible problem:

- Training may become very slow.
- The model may make little progress within the available training time.

### Important correction

We do not reduce the learning rate because the weight itself has become small.

We reduce it because we want to change the size of the optimizer’s updates as training progresses.

---

## 5. How do we choose the starting learning rate?

There is no single correct starting learning rate for every model and dataset.

A practical approach is to test several candidate values.

For example:

    0.1
    0.01
    0.001

Train each candidate for a short, comparable run and observe the loss.

### Case A — Learning rate may be too high

Example training loss:

    Epoch 1: 2.0
    Epoch 2: 8.5
    Epoch 3: 3.1
    Epoch 4: 12.0

The loss is jumping around and becoming much larger.

This can indicate that the learning rate is too high, although other problems can also cause unstable loss.

Try a smaller learning rate.

### Case B — Learning rate may be too low

Example training loss:

    Epoch 1: 2.00
    Epoch 2: 1.99
    Epoch 3: 1.98
    Epoch 4: 1.97

The loss is decreasing very slowly.

The learning rate may be too low. Try a larger value and compare.

### Case C — Learning rate appears useful

Example training loss:

    Epoch 1: 2.0
    Epoch 2: 1.4
    Epoch 3: 1.0
    Epoch 4: 0.8

The loss is decreasing steadily.

This learning rate may be a reasonable candidate. Also check validation performance, not only training loss.

These patterns are clues, not guaranteed diagnoses.

---

## 6. How do we choose when to reduce the learning rate?

We do not always reduce it after 2 epochs.

The timing is a setting we choose.

Possible approaches:

1. Reduce it after a fixed number of epochs.
2. Reduce it when validation loss stops improving.
3. Use a schedule that gradually changes it throughout training.
4. Use a schedule that first increases it and later decreases it.

The correct choice depends on the model, dataset, optimizer, and training results.

---

## 7. How do we choose how much to reduce it?

We choose a reduction factor.

For example:

    learning_rate = learning_rate * 0.5

This means the new learning rate is half the previous value.

Another example:

    learning_rate = learning_rate * 0.1

This means the new learning rate is one-tenth of the previous value.

Dividing by 2 is the same as multiplying by 0.5.

Dividing by 10 is the same as multiplying by 0.1.

Neither one is mandatory. They are different schedule settings to test.

---

# PART A — STEP DECAY

## 8. What is step decay?

Step decay keeps the learning rate constant for a chosen number of epochs, then reduces it suddenly.

For example, choose:

    starting_learning_rate = 0.1
    reduce_every = 2 epochs
    reduction_factor = 0.5

This means:

- Use 0.1 for the first 2 epochs.
- Then multiply it by 0.5.
- Use the new value for the next 2 epochs.
- Repeat.

## 9. Step-decay calculation

Starting learning rate:

    LR = 0.1

Reduction factor:

    factor = 0.5

Reduce after every 2 epochs.

### Epochs 1 and 2

    LR = 0.1

No reduction has happened yet.

### After Epoch 2

    new_LR = old_LR * factor
            = 0.1 * 0.5
            = 0.05

### Epochs 3 and 4

    LR = 0.05

### After Epoch 4

    new_LR = 0.05 * 0.5
            = 0.025

### Epochs 5 and 6

    LR = 0.025

### Schedule table

    Epoch 1: 0.1
    Epoch 2: 0.1
    Epoch 3: 0.05
    Epoch 4: 0.05
    Epoch 5: 0.025
    Epoch 6: 0.025

The learning rate changes after every 2 epochs.

## 10. Step-decay formula

Let:

    initial_lr = starting learning rate
    factor = reduction multiplier
    interval = number of epochs between reductions
    epoch = current epoch, starting from 0

Then:

    number_of_reductions = epoch // interval

    current_lr = initial_lr * factor ** number_of_reductions

For the example:

    initial_lr = 0.1
    factor = 0.5
    interval = 2

At epoch index 0:

    reductions = 0 // 2 = 0
    LR = 0.1 * 0.5 ** 0
       = 0.1

At epoch index 1:

    reductions = 1 // 2 = 0
    LR = 0.1 * 0.5 ** 0
       = 0.1

At epoch index 2:

    reductions = 2 // 2 = 1
    LR = 0.1 * 0.5 ** 1
       = 0.05

At epoch index 4:

    reductions = 4 // 2 = 2
    LR = 0.1 * 0.5 ** 2
       = 0.025

---

# PART B — CALCULATING WEIGHT UPDATES WITH A SCHEDULE

## 11. Example using Gradient Descent

Suppose:

    starting_weight = 10
    gradient = 4

The schedule is:

    Epochs 1 and 2: LR = 0.1
    Epochs 3 and 4: LR = 0.05

For this simple calculation, assume the gradient stays equal to 4 at every step.

### Epoch 1

    update = LR * gradient
            = 0.1 * 4
            = 0.4

    new_weight = 10 - 0.4
               = 9.6

### Epoch 2

The learning rate is still 0.1.

    update = 0.1 * 4
            = 0.4

    new_weight = 9.6 - 0.4
               = 9.2

### Epoch 3

The schedule has reduced LR to 0.05.

    update = 0.05 * 4
            = 0.2

    new_weight = 9.2 - 0.2
               = 9.0

### Epoch 4

    update = 0.05 * 4
            = 0.2

    new_weight = 9.0 - 0.2
               = 8.8

### Calculation table

    Epoch | LR   | Gradient | Update | Weight
    ------|------|----------|--------|-------
    Start | —    | —        | —      | 10.0
    1     | 0.1  | 4        | 0.4    | 9.6
    2     | 0.1  | 4        | 0.4    | 9.2
    3     | 0.05 | 4        | 0.2    | 9.0
    4     | 0.05 | 4        | 0.2    | 8.8

The gradient was held constant only to make the calculation easy to follow. In real training, the gradient usually changes after the weight changes.

---

# PART C — OTHER COMMON SCHEDULES

## 12. Exponential decay

Exponential decay reduces the learning rate gradually rather than waiting for a sudden step.

A simple formula is:

    current_lr = initial_lr * decay_rate ** epoch

Example:

    initial_lr = 0.1
    decay_rate = 0.9

Epoch 0:

    LR = 0.1 * 0.9 ** 0
       = 0.1

Epoch 1:

    LR = 0.1 * 0.9 ** 1
       = 0.09

Epoch 2:

    LR = 0.1 * 0.9 ** 2
       = 0.081

Epoch 3:

    LR = 0.1 * 0.9 ** 3
       = 0.0729

The learning rate decreases by 10% each epoch in this example.

The 0.9 value is a chosen setting, not a universal value.

## 13. Reduce-on-plateau

This schedule watches a metric, often validation loss.

It reduces the learning rate when the metric has stopped improving for a chosen number of checks.

Example settings:

    starting_lr = 0.1
    factor = 0.5
    patience = 2

Suppose validation loss is:

    Check 1: 0.80
    Check 2: 0.70
    Check 3: 0.70
    Check 4: 0.71
    Check 5: 0.70

The validation loss improved at Check 2.

After that, it did not improve for several checks. If the chosen patience rule is met, the scheduler reduces LR:

    new_lr = 0.1 * 0.5
            = 0.05

Important:

- The scheduler needs a metric to monitor.
- It usually monitors validation loss, not training loss.
- The exact moment of reduction depends on the patience and threshold settings.
- It does not automatically know the best possible learning rate.

## 14. Cosine decay

Cosine decay gradually reduces the learning rate along a cosine-shaped curve.

A common formula is:

    lr = minimum_lr
         + 0.5 * (initial_lr - minimum_lr)
         * (1 + cos(pi * progress))

Where:

    progress = 0 at the start
    progress = 1 at the end

Example:

    initial_lr = 0.1
    minimum_lr = 0.0

At the start:

    progress = 0
    cos(0) = 1

    lr = 0 + 0.5 * (0.1 - 0) * (1 + 1)
       = 0.1

Halfway:

    progress = 0.5
    cos(pi * 0.5) = 0

    lr = 0 + 0.5 * 0.1 * (1 + 0)
       = 0.05

At the end:

    progress = 1
    cos(pi) = -1

    lr = 0 + 0.5 * 0.1 * (1 - 1)
       = 0

The learning rate decreases smoothly from 0.1 to 0.

In practice, we often choose a nonzero minimum learning rate.

## 15. Warm-up followed by decay

Some training setups start with a small learning rate, increase it gradually, and then reduce it later.

The increasing beginning is called warm-up.

Example:

    Step 1: 0.01
    Step 2: 0.02
    Step 3: 0.03
    Step 4: 0.04
    Step 5: 0.05

After warm-up, the schedule may use step decay, cosine decay, or another rule.

Warm-up can help some training setups avoid very large early updates. It is not required for every model.

---

# PART D — SCRATCH PYTHON CODE

## 16. Scratch code: step decay by epoch

This code changes the learning rate every 2 epochs.

    initial_lr = 0.1
    factor = 0.5
    interval = 2

    for epoch in range(6):
        number_of_reductions = epoch // interval
        learning_rate = initial_lr * (factor ** number_of_reductions)

        print(
            "Epoch:", epoch + 1,
            "Learning rate:", learning_rate
        )

Expected output:

    Epoch: 1 Learning rate: 0.1
    Epoch: 2 Learning rate: 0.1
    Epoch: 3 Learning rate: 0.05
    Epoch: 4 Learning rate: 0.05
    Epoch: 5 Learning rate: 0.025
    Epoch: 6 Learning rate: 0.025

## 17. Scratch code: step decay with weight updates

This uses a simple model:

    prediction = weight * x
    gradient = (prediction - y) * x

The learning rate changes every 2 epochs.

    x = 1
    y = 5

    weight = 10

    initial_lr = 0.1
    factor = 0.5
    interval = 2

    for epoch in range(6):
        # Choose this epoch's learning rate
        number_of_reductions = epoch // interval
        learning_rate = initial_lr * (factor ** number_of_reductions)

        # Make prediction using current weight
        prediction = weight * x

        # Calculate gradient
        gradient = (prediction - y) * x

        # Calculate update
        update = learning_rate * gradient

        # Update weight
        weight = weight - update

        print(
            "Epoch:", epoch + 1,
            "LR:", learning_rate,
            "Gradient:", gradient,
            "Update:", update,
            "Weight:", weight
        )

Notice that the gradient is recalculated each epoch because the weight changes.

## 18. Scratch code: exponential decay

    initial_lr = 0.1
    decay_rate = 0.9

    for epoch in range(6):
        learning_rate = initial_lr * (decay_rate ** epoch)

        print(
            "Epoch:", epoch + 1,
            "Learning rate:", learning_rate
        )

Expected learning rates:

    0.1
    0.09
    0.081
    0.0729
    0.06561
    0.059049

## 19. Scratch code: reduce when validation loss plateaus

This is a simplified demonstration. It reduces LR after 2 consecutive checks without improvement.

    learning_rate = 0.1
    factor = 0.5
    patience = 2

    validation_losses = [0.8, 0.7, 0.7, 0.71, 0.70, 0.65]

    best_loss = float("inf")
    checks_without_improvement = 0

    for check, validation_loss in enumerate(validation_losses, start=1):

        if validation_loss < best_loss:
            best_loss = validation_loss
            checks_without_improvement = 0
        else:
            checks_without_improvement += 1

        if checks_without_improvement >= patience:
            learning_rate = learning_rate * factor
            checks_without_improvement = 0

        print(
            "Check:", check,
            "Validation loss:", validation_loss,
            "Learning rate:", learning_rate
        )

This is a teaching version. Real scheduler implementations may include additional rules, such as a minimum learning rate and a threshold for deciding whether improvement occurred.

---

# PART E — PYTORCH

## 20. How PyTorch scheduling works

PyTorch separates the optimizer from the scheduler.

The optimizer updates the model parameters.

The scheduler changes the optimizer’s learning rate.

Typical order for an epoch-based schedule:

    train for one epoch
    optimizer.step() happens during training
    scheduler.step() changes LR according to its rule

The scheduler does not replace the optimizer.

## 21. PyTorch StepLR

StepLR reduces the learning rate after a chosen number of scheduler steps.

Example:

    import torch

    model = torch.nn.Linear(1, 1)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.1
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=2,
        gamma=0.5
    )

Meaning:

    step_size = 2
        Reduce LR every 2 scheduler steps.

    gamma = 0.5
        Multiply LR by 0.5 each time.

Training loop:

    for epoch in range(6):
        # Your training batches go here.
        # Each batch calculates loss, calls backward(),
        # and calls optimizer.step().

        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print("Epoch:", epoch + 1, "LR:", current_lr)

Expected epoch-level learning rates after scheduler.step():

    Epoch 1: 0.1
    Epoch 2: 0.05
    Epoch 3: 0.05
    Epoch 4: 0.025
    Epoch 5: 0.025
    Epoch 6: 0.0125

The displayed values are the LR after each scheduler step. If you want the LR to remain at 0.1 for the first two complete epochs and then become 0.05 for Epoch 3, be careful about whether you call the scheduler before or after the epoch’s training. The scheduler’s step timing determines which epoch uses each value.

## 22. PyTorch StepLR with explicit training structure

    import torch

    model = torch.nn.Linear(1, 1)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.1
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=2,
        gamma=0.5
    )

    for epoch in range(6):

        # -------------------------
        # Training for this epoch
        # -------------------------
        for x_batch, y_batch in train_loader:
            prediction = model(x_batch)
            loss = loss_function(prediction, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Change LR after completing this epoch
        scheduler.step()

        print(
            "Finished epoch:", epoch + 1,
            "Next epoch LR:", optimizer.param_groups[0]["lr"]
        )

The scheduler changes the LR for the next training period.

## 23. PyTorch ExponentialLR

    import torch

    model = torch.nn.Linear(1, 1)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.1
    )

    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer,
        gamma=0.9
    )

    for epoch in range(6):
        # Train for one epoch here.

        scheduler.step()

        print(
            "Epoch:", epoch + 1,
            "Next LR:", optimizer.param_groups[0]["lr"]
        )

The learning rate is multiplied by 0.9 each time scheduler.step() is called.

## 24. PyTorch ReduceLROnPlateau

This scheduler needs a metric, such as validation loss.

    import torch

    model = torch.nn.Linear(1, 1)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    for epoch in range(10):

        # Train for one epoch here.

        # Calculate validation loss after the epoch.
        validation_loss = evaluate_validation_loss(model)

        # Pass the monitored metric to the scheduler.
        scheduler.step(validation_loss)

        print(
            "Epoch:", epoch + 1,
            "Validation loss:", validation_loss,
            "LR:", optimizer.param_groups[0]["lr"]
        )

Meaning:

    mode="min"
        Lower validation loss is better.

    factor=0.5
        When reduction is triggered, multiply LR by 0.5.

    patience=2
        Allow two checks without improvement before reducing LR,
        according to the scheduler's rule.

Unlike StepLR, ReduceLROnPlateau does not reduce LR merely because a fixed number of epochs has passed. It reacts to the monitored metric.

## 25. PyTorch CosineAnnealingLR

    import torch

    model = torch.nn.Linear(1, 1)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=10,
        eta_min=0.0001
    )

    for epoch in range(10):
        # Train for one epoch here.

        scheduler.step()

        print(
            "Epoch:", epoch + 1,
            "Next LR:", optimizer.param_groups[0]["lr"]
        )

Meaning:

    T_max=10
        The cosine schedule is configured over 10 scheduler steps.

    eta_min=0.0001
        The minimum learning rate for the schedule.

The learning rate gradually moves from the starting value toward eta_min.

---

# PART F — LEARNING-RATE SCHEDULING WITH ADAM

## 26. Does scheduling work with Adam?

Yes.

Adam calculates its own update using its two memories:

    m = first-moment memory
    v = second-moment memory

Then Adam uses the learning rate to scale its parameter update.

Simplified Adam update:

    parameter_update = learning_rate * adam_direction

    new_weight = old_weight - parameter_update

The schedule changes the learning rate used by Adam. It does not replace Adam’s m and v calculations.

## 27. Scratch Adam with a changing learning rate

This simplified code leaves out Adam’s bias correction.

    x = 1
    y = 5

    weight = 10

    beta1 = 0.8
    beta2 = 0.5

    m = 0
    v = 0

    initial_lr = 0.1
    factor = 0.5
    interval = 2

    for epoch in range(6):

        # Choose the learning rate for this epoch
        number_of_reductions = epoch // interval
        learning_rate = initial_lr * (factor ** number_of_reductions)

        # Calculate prediction and gradient
        prediction = weight * x
        gradient = (prediction - y) * x

        # Update Adam's first memory
        m = beta1 * m + (1 - beta1) * gradient

        # Update Adam's second memory
        v = beta2 * v + (1 - beta2) * (gradient ** 2)

        # Simplified Adam direction, without bias correction
        adam_direction = m / (v ** 0.5)

        # Apply scheduled learning rate
        weight = weight - learning_rate * adam_direction

        print(
            "Epoch:", epoch + 1,
            "LR:", learning_rate,
            "Gradient:", gradient,
            "m:", m,
            "v:", v,
            "Weight:", weight
        )

What changes each epoch?

- The gradient is recalculated.
- Adam’s m memory is updated.
- Adam’s v memory is updated.
- The schedule chooses the learning rate.
- Adam uses that learning rate to update the weight.

The schedule does not reset m or v.

## 28. PyTorch Adam with StepLR

    import torch

    model = torch.nn.Linear(1, 1)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=5,
        gamma=0.5
    )

    for epoch in range(20):

        # Train the model for one epoch.
        for x_batch, y_batch in train_loader:
            prediction = model(x_batch)
            loss = loss_function(prediction, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Reduce LR according to the schedule.
        scheduler.step()

        print(
            "Epoch:", epoch + 1,
            "Adam learning rate:", optimizer.param_groups[0]["lr"]
        )

Here:

    Initial LR = 0.001
    Every 5 scheduler steps, LR is multiplied by 0.5.

Adam continues to maintain its internal memories while the learning rate changes.

---

# PART G — IMPORTANT PRACTICAL POINTS

## 29. Learning rate and schedule are separate choices

You choose:

    1. Starting learning rate
    2. Schedule type
    3. When the schedule changes LR
    4. How much LR changes
    5. Minimum LR, if the schedule uses one

These choices are tested using training and validation results.

## 30. Do not choose a schedule only by training loss

Training loss tells you how well the model fits the training data.

Validation loss tells you how well it performs on data not used for the weight updates.

A schedule may lower training loss while validation performance gets worse.

So, when deciding whether a schedule helps, compare:

    training loss
    validation loss
    relevant validation metrics

## 31. Scheduler timing matters

A scheduler may be stepped:

    once per epoch

or:

    once per optimizer step

If the scheduler is stepped once per batch, a setting such as step_size=5 means 5 scheduler steps—not 5 epochs.

If there are 100 batches per epoch:

    5 scheduler steps = 5 batches
    500 scheduler steps = 5 epochs

Always check whether the schedule is defined in epochs or optimizer steps.

## 32. Common mistakes

### Mistake 1 — Assuming LR must always decrease

Some schedules increase LR during warm-up before decreasing it.

### Mistake 2 — Assuming divide by 10 is mandatory

The reduction factor is a setting. We test different values.

### Mistake 3 — Assuming every schedule changes after 2 epochs

The timing is a setting. Some schedules change every epoch, some every several epochs, and some react to validation performance.

### Mistake 4 — Thinking the scheduler updates weights

The optimizer updates weights. The scheduler changes the optimizer’s learning rate.

### Mistake 5 — Resetting Adam’s memories when LR changes

Changing the learning rate does not normally reset Adam’s m and v memories.

### Mistake 6 — Calling a metric-based scheduler without a metric

ReduceLROnPlateau needs the monitored metric passed to scheduler.step(), such as validation loss.

---

# FINAL SUMMARY

Learning-rate scheduling means changing the learning rate during training according to a rule.

A schedule may:

- Reduce LR after a fixed number of epochs.
- Gradually reduce LR.
- Reduce LR when validation performance stops improving.
- Increase LR during warm-up and reduce it later.

We choose the starting LR, schedule type, timing, and reduction amount by testing and observing training and validation behavior.

The optimizer still calculates gradients and updates weights. The scheduler changes the learning rate used by the optimizer.

The next useful practice is to calculate one complete step-decay example by hand, then run the same schedule in scratch Python and PyTorch and compare the learning-rate values.
