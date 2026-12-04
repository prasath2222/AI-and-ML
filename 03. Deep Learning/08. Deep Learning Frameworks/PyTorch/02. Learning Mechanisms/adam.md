# Adam — Batch Gradient Descent and SGD

We’ll use the same model and dataset as the Momentum notes.

## Example model

    prediction = weight * x
    loss = 0.5 * (prediction - y) ** 2
    gradient = (prediction - y) * x

Dataset:

| Row | Input (x) | Correct answer (y) |
|---|---:|---:|
| 1 | 1 | 4 |
| 2 | 1 | 2 |

Settings:

    starting_weight = 10
    learning_rate = 0.1
    beta1 = 0.8
    beta2 = 0.5
    starting_m = 0
    starting_v = 0

Adam keeps two memories:

    m = gradient memory
    v = squared-gradient memory

Formulas:

    m = beta1 * previous_m + (1 - beta1) * current_gradient

    v = beta2 * previous_v + (1 - beta2) * current_gradient²

    p = m / sqrt(v)

    weight = weight - learning_rate * p

For these manual calculations, we are **leaving out Adam’s bias correction**, as in the earlier notes.

---

# 1. Batch Gradient Descent + Adam

Batch GD calculates gradients for all rows using the same starting
weight. It averages those gradients, then updates Adam’s memories
and the weight once.

## Step 1 — Calculate Row 1 gradient

Starting weight = 10.

    prediction = weight * x
               = 10 * 1
               = 10

    gradient = (prediction - y) * x
             = (10 - 4) * 1
             = 6

Row 1 gradient = 6.

## Step 2 — Calculate Row 2 gradient

The weight has not been updated, so Row 2 also uses weight = 10.

    prediction = weight * x
               = 10 * 1
               = 10

    gradient = (prediction - y) * x
             = (10 - 2) * 1
             = 8

Row 2 gradient = 8.

## Step 3 — Average the gradients

    total_gradient = 6 + 8
                   = 14

    g = total_gradient / number_of_rows
      = 14 / 2
      = 7

The batch gradient is 7.

## Step 4 — Update Adam’s first memory (m)

Starting m = 0.

    m = beta1 * previous_m + (1 - beta1) * g
      = 0.8 * 0 + (1 - 0.8) * 7
      = 0 + 0.2 * 7
      = 1.4

New m = 1.4.

## Step 5 — Update Adam’s second memory (v)

Starting v = 0.

    v = beta2 * previous_v + (1 - beta2) * g²
      = 0.5 * 0 + (1 - 0.5) * 7²
      = 0 + 0.5 * 49
      = 24.5

New v = 24.5.

## Step 6 — Calculate p

    p = m / sqrt(v)
      = 1.4 / sqrt(24.5)
      ≈ 1.4 / 4.9497
      ≈ 0.2828

## Step 7 — Update the weight once

    new_weight = weight - learning_rate * p
               = 10 - 0.1 * 0.2828
               = 10 - 0.02828
               ≈ 9.9717

Batch GD + Adam result after one epoch:

    weight = 9.9717
    m = 1.4
    v = 24.5

Both rows were used to calculate the gradients. The gradients were
averaged, m and v were updated once, and the weight was updated once.

---

# 2. SGD + Adam

SGD processes one row at a time. After each row, it calculates a
fresh gradient, updates Adam’s memories, and updates the weight.
The next row uses the updated weight and saved memories.

## Row 1

### Step 1 — Calculate Row 1 gradient

Starting weight = 10.

    prediction = weight * x
               = 10 * 1
               = 10

    gradient = (prediction - y) * x
             = (10 - 4) * 1
             = 6

Row 1 gradient = 6.

### Step 2 — Update Adam’s first memory (m)

Starting m = 0.

    m = beta1 * previous_m + (1 - beta1) * g
      = 0.8 * 0 + 0.2 * 6
      = 1.2

Row 1 m = 1.2.

### Step 3 — Update Adam’s second memory (v)

Starting v = 0.

    v = beta2 * previous_v + (1 - beta2) * g²
      = 0.5 * 0 + 0.5 * 6²
      = 0.5 * 36
      = 18

Row 1 v = 18.

### Step 4 — Calculate p

    p = m / sqrt(v)
      = 1.2 / sqrt(18)
      ≈ 1.2 / 4.2426
      ≈ 0.2828

### Step 5 — Update weight after Row 1

    new_weight = weight - learning_rate * p
               = 10 - 0.1 * 0.2828
               ≈ 9.9717

Save for Row 2:

    weight = 9.9717
    m = 1.2
    v = 18

## Row 2

Row 2 uses the updated weight and saved Adam memories.

### Step 1 — Calculate Row 2 gradient

    prediction = weight * x
               = 9.9717 * 1
               = 9.9717

    gradient = (prediction - y) * x
             = (9.9717 - 2) * 1
             ≈ 7.9717

Row 2 gradient ≈ 7.9717.

### Step 2 — Update Adam’s first memory (m)

Use Row 1’s saved m = 1.2.

    m = beta1 * previous_m + (1 - beta1) * g
      = 0.8 * 1.2 + 0.2 * 7.9717
      = 0.96 + 1.59434
      ≈ 2.55434

Row 2 m ≈ 2.55434.

### Step 3 — Update Adam’s second memory (v)

Use Row 1’s saved v = 18.

    v = beta2 * previous_v + (1 - beta2) * g²
      = 0.5 * 18 + 0.5 * 7.9717²
      = 9 + 0.5 * 63.548
      ≈ 40.774

Row 2 v ≈ 40.774.

### Step 4 — Calculate p

    p = m / sqrt(v)
      = 2.55434 / sqrt(40.774)
      ≈ 2.55434 / 6.3855
      ≈ 0.4000

### Step 5 — Update weight after Row 2

    new_weight = weight - learning_rate * p
               = 9.9717 - 0.1 * 0.4000
               ≈ 9.9317

SGD + Adam result after one epoch:

    weight ≈ 9.9317
    m ≈ 2.55434
    v ≈ 40.774

---

# 3. Batch GD vs SGD — After One Epoch

Batch GD:

    Row 1 gradient = 6
    Row 2 gradient = 8
    Average gradient = 7

    m = 1.4
    v = 24.5
    p ≈ 0.2828

    Weight updated once:
    10 -> 9.9717

SGD:

    Row 1:
        gradient = 6
        m = 1.2
        v = 18
        p ≈ 0.2828
        weight: 10 -> 9.9717

    Row 2 uses the updated weight:
        gradient ≈ 7.9717
        m ≈ 2.55434
        v ≈ 40.774
        p ≈ 0.4000
        weight: 9.9717 -> 9.9317

Main difference:

- Batch GD: all rows -> average gradient -> update m and v once
  -> update weight once per epoch.
- SGD: each row -> fresh gradient -> update m and v
  -> update weight after every row.

---

# 4. Scratch Python Code

The code uses the same model:

    prediction = weight * x
    loss = 0.5 * (prediction - y) ** 2
    gradient = (prediction - y) * x

Dataset:

    data = [
        (1, 4),
        (1, 2)
    ]

Settings:

    learning_rate = 0.1
    beta1 = 0.8
    beta2 = 0.5

These scratch implementations leave out Adam’s bias correction.

## 4.1 Batch Gradient Descent + Adam

    data = [
        (1, 4),
        (1, 2)
    ]

    learning_rate = 0.1
    beta1 = 0.8
    beta2 = 0.5

    weight = 10
    m = 0
    v = 0

    for epoch in range(1):  # one epoch
        total_gradient = 0

        # Calculate gradients for all rows
        for x, y in data:
            prediction = weight * x
            gradient = (prediction - y) * x
            total_gradient += gradient

        # Average the gradients
        g = total_gradient / len(data)

        # Adam 1: update gradient memory
        m = beta1 * m + (1 - beta1) * g

        # Adam 2: update squared-gradient memory
        v = beta2 * v + (1 - beta2) * (g ** 2)

        # Calculate p
        p = m / (v ** 0.5)

        # Update weight once after all rows
        weight = weight - learning_rate * p

        print("Batch GD weight:", weight)

Expected result:

    Batch GD weight: 9.9717

## 4.2 SGD + Adam

    data = [
        (1, 4),
        (1, 2)
    ]

    learning_rate = 0.1
    beta1 = 0.8
    beta2 = 0.5

    weight = 10
    m = 0
    v = 0

    for epoch in range(1):  # one epoch
        for x, y in data:
            # Prediction using the current weight
            prediction = weight * x

            # Fresh gradient for this row
            g = (prediction - y) * x

            # Adam 1: update m using previous m
            m = beta1 * m + (1 - beta1) * g

            # Adam 2: update v using previous v
            v = beta2 * v + (1 - beta2) * (g ** 2)

            # Calculate p
            p = m / (v ** 0.5)

            # Update weight after this row
            weight = weight - learning_rate * p

            print("SGD weight after row:", weight)

Expected results:

    SGD weight after row: 9.9717
    SGD weight after row: 9.9317

Remember:

    m and v start at zero.
    After each update, their new values are saved.
    They are not reset for the next row or epoch.

---

# 5. PyTorch Code

In PyTorch, Adam calculates and saves m and v internally.

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.1,
        betas=(0.8, 0.5)
    )

Important difference from the scratch calculations:

    PyTorch Adam uses bias correction by default.
    The manual calculations above leave bias correction out.

Therefore, PyTorch’s printed weights will not exactly match the
simplified scratch calculations.

## 5.1 Batch Gradient Descent + Adam

Both rows are used to calculate one loss and one gradient.
Adam updates the weight once.

    import torch

    # Input rows and correct answers
    x = torch.tensor([[1.0], [1.0]])
    y = torch.tensor([[4.0], [2.0]])

    # Starting weight
    weight = torch.nn.Parameter(torch.tensor([[10.0]]))

    # Adam optimizer
    optimizer = torch.optim.Adam(
        [weight],
        lr=0.1,
        betas=(0.8, 0.5)
    )

    # One batch: use both rows together
    prediction = x * weight
    loss = 0.5 * ((prediction - y) ** 2).mean()

    optimizer.zero_grad()  # clear previous gradient
    loss.backward()        # calculate gradient using both rows
    optimizer.step()       # Adam updates weight and its memories

    print("Weight:", weight.item())

## 5.2 SGD + Adam

Each row is processed separately.
Adam updates the weight after each row.

    import torch

    # Input rows and correct answers
    x = torch.tensor([[1.0], [1.0]])
    y = torch.tensor([[4.0], [2.0]])

    # Starting weight
    weight = torch.nn.Parameter(torch.tensor([[10.0]]))

    # Adam optimizer
    optimizer = torch.optim.Adam(
        [weight],
        lr=0.1,
        betas=(0.8, 0.5)
    )

    # One epoch: process one row at a time
    for i in range(len(x)):
        prediction = x[i] * weight
        loss = 0.5 * ((prediction - y[i]) ** 2).mean()

        optimizer.zero_grad()  # clear previous gradient
        loss.backward()        # calculate this row's gradient
        optimizer.step()       # Adam updates weight and its memories

        print("Weight after row", i + 1, ":", weight.item())

## What PyTorch Is Doing

For each optimizer.step():

- loss.backward() calculates the current gradient.
- Adam updates its first memory m.
- Adam updates its second memory v.
- Adam applies bias correction.
- Adam updates the weight.
- Adam keeps its memories for the next step.

Important:

- In the batch code, optimizer.step() runs once after using both rows.
- In the SGD code, optimizer.step() runs once per row.
- zero_grad() clears the old gradient. It does NOT reset Adam’s memories.
- PyTorch Adam uses bias correction; the scratch calculations above do not.

Next, we can calculate the exact PyTorch outputs step by step, including bias correction.
