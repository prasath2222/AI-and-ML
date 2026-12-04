# Momentum — Batch Gradient Descent and SGD

We’ll use the same example values from the notes.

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

    starting weight = 10
    learning_rate = 0.1
    beta = 0.8
    starting momentum = 0

Momentum formula:

    momentum = beta * previous_momentum + current_gradient

Weight update:

    weight = weight - learning_rate * momentum

Momentum is saved between updates. It is not reset to zero after every
row or epoch.

---

# 1. Batch Gradient Descent + Momentum

Batch GD calculates gradients for ALL rows using the same starting
weight. It then averages those gradients and updates the weight once.

## Step 1 — Calculate Row 1 gradient

Starting weight is 10.

    prediction = weight * x
               = 10 * 1
               = 10

    gradient = (prediction - y) * x
             = (10 - 4) * 1
             = 6

Row 1 gradient = 6.

## Step 2 — Calculate Row 2 gradient

Batch GD has not updated the weight yet. Row 2 also uses weight 10.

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

    average_gradient = total_gradient / number_of_rows
                     = 14 / 2
                     = 7

The gradient used for this batch update is 7.

## Step 4 — Calculate momentum

Starting momentum = 0.

    momentum = beta * previous_momentum + current_gradient
             = 0.8 * 0 + 7
             = 7

New momentum = 7.

## Step 5 — Update the weight once

    new_weight = weight - learning_rate * momentum
               = 10 - 0.1 * 7
               = 10 - 0.7
               = 9.3

Batch GD result after one epoch:

    weight = 9.3
    momentum = 7

### Batch GD summary

| Stage | Value |
|---|---:|
| Row 1 gradient | 6 |
| Row 2 gradient | 8 |
| Average gradient | 7 |
| Momentum | 7 |
| Weight before update | 10 |
| Weight after update | 9.3 |

Both rows were used to calculate the gradients. The gradients were
averaged, momentum was updated once, and the weight was updated once.

---

# 2. SGD + Momentum

SGD processes one row at a time. After each row, it updates momentum
and weight. The next row uses the newly updated weight and momentum.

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

### Step 2 — Calculate momentum

Starting momentum = 0.

    momentum = beta * previous_momentum + current_gradient
             = 0.8 * 0 + 6
             = 6

Row 1 momentum = 6.

### Step 3 — Update weight after Row 1

    new_weight = weight - learning_rate * momentum
               = 10 - 0.1 * 6
               = 10 - 0.6
               = 9.4

Save these values for Row 2:

    weight = 9.4
    momentum = 6

## Row 2

Row 2 uses the updated weight 9.4 and saved momentum 6.

### Step 1 — Calculate Row 2 gradient

    prediction = weight * x
               = 9.4 * 1
               = 9.4

    gradient = (prediction - y) * x
             = (9.4 - 2) * 1
             = 7.4

Row 2 gradient = 7.4.

### Step 2 — Calculate new momentum

Use Row 1's saved momentum = 6.

    momentum = beta * previous_momentum + current_gradient
             = 0.8 * 6 + 7.4
             = 4.8 + 7.4
             = 12.2

Row 2 momentum = 12.2.

### Step 3 — Update weight after Row 2

    new_weight = weight - learning_rate * momentum
               = 9.4 - 0.1 * 12.2
               = 9.4 - 1.22
               = 8.18

SGD result after one epoch:

    weight = 8.18
    momentum = 12.2

### SGD summary

| Stage | Gradient | Momentum | Weight |
|---|---:|---:|---:|
| Start | — | 0 | 10 |
| After Row 1 | 6 | 6 | 9.4 |
| After Row 2 | 7.4 | 12.2 | 8.18 |

---

# 3. Batch GD vs SGD — After One Epoch

Batch GD:

    Row 1 gradient = 6
    Row 2 gradient = 8
    Average gradient = 7
    Momentum = 7
    Weight updated once: 10 -> 9.3

SGD:

    Row 1 gradient = 6
    Row 1 momentum = 6
    Weight: 10 -> 9.4

    Row 2 uses weight 9.4
    Row 2 gradient = 7.4
    Row 2 momentum = 12.2
    Weight: 9.4 -> 8.18

Main difference:

- Batch GD: all rows -> average gradient -> one momentum update
  -> one weight update per epoch.
- SGD: each row -> fresh gradient -> momentum update
  -> weight update after every row.

---

# 4. Scratch Python Code

The code uses the same model and dataset:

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
    beta = 0.8

## 4.1 Batch Gradient Descent + Momentum

Batch GD calculates gradients for all rows, averages them, then
updates momentum and weight once.

    data = [
        (1, 4),
        (1, 2)
    ]

    learning_rate = 0.1
    beta = 0.8

    weight = 10
    momentum = 0

    for epoch in range(1):  # one epoch
        total_gradient = 0

        # Calculate gradients for all rows
        for x, y in data:
            prediction = weight * x
            gradient = (prediction - y) * x
            total_gradient += gradient

        # Average the gradients
        g = total_gradient / len(data)

        # Momentum: keep 80% of previous momentum + current gradient
        momentum = beta * momentum + g

        # Update weight once
        weight = weight - learning_rate * momentum

        print("Batch GD weight:", weight)

Expected calculation:

    Row 1 gradient = 6
    Row 2 gradient = 8
    Average gradient = 7
    Momentum = 0.8 * 0 + 7 = 7
    Weight = 10 - 0.1 * 7 = 9.3

Output:

    Batch GD weight: 9.3

## 4.2 SGD + Momentum

SGD calculates a gradient and updates momentum and weight after each
row. The next row uses the updated weight and momentum.

    data = [
        (1, 4),
        (1, 2)
    ]

    learning_rate = 0.1
    beta = 0.8

    weight = 10
    momentum = 0

    for epoch in range(1):  # one epoch
        for x, y in data:
            # Prediction using the current weight
            prediction = weight * x

            # Fresh gradient for this row
            g = (prediction - y) * x

            # Keep 80% of previous momentum + current gradient
            momentum = beta * momentum + g

            # Update weight after this row
            weight = weight - learning_rate * momentum

            print("SGD weight after row:", weight)

Expected calculations:

    Row 1:
        gradient = 6
        momentum = 0.8 * 0 + 6 = 6
        weight = 10 - 0.1 * 6 = 9.4

    Row 2:
        gradient = (9.4 - 2) * 1 = 7.4
        momentum = 0.8 * 6 + 7.4 = 12.2
        weight = 9.4 - 0.1 * 12.2 = 8.18

Output:

    SGD weight after row: 9.4
    SGD weight after row: 8.18

Remember:

    momentum = 0 at the start.
    After the first update, momentum is carried forward.
    It is not reset for the next row or epoch.

---

# 5. PyTorch Code

In PyTorch, you don’t usually calculate momentum yourself. You tell
the optimizer to use it:

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.1,
        momentum=0.8
    )

PyTorch calculates the gradients and carries the momentum memory
for you.

## 5.1 Batch Gradient Descent + Momentum

All rows are used to calculate the loss. Then PyTorch updates the
weight once.

    import torch

    # Two rows: x and correct answer y
    x = torch.tensor([[1.0], [1.0]])
    y = torch.tensor([[4.0], [2.0]])

    # One weight, starting at 10
    weight = torch.nn.Parameter(torch.tensor([[10.0]]))

    optimizer = torch.optim.SGD(
        [weight],
        lr=0.1,
        momentum=0.8
    )

    # One epoch: use all rows together
    prediction = x * weight
    loss = 0.5 * ((prediction - y) ** 2).mean()

    optimizer.zero_grad()  # clear old gradients
    loss.backward()        # calculate gradient
    optimizer.step()       # update weight using gradient + momentum

    print("Weight:", weight.item())

### What happens in this batch code?

Both rows use weight 10.

    Row 1 gradient = 6
    Row 2 gradient = 8
    Mean gradient = (6 + 8) / 2 = 7

PyTorch performs one optimizer step using the batch gradient.

With PyTorch's default SGD momentum behavior, the first momentum buffer
starts from the current gradient, so the weight becomes:

    weight = 10 - 0.1 * 7
           = 9.3

Output:

    Weight: 9.3

## 5.2 SGD + Momentum

Each row is processed separately. PyTorch updates the weight after
each row.

    import torch

    x = torch.tensor([[1.0], [1.0]])
    y = torch.tensor([[4.0], [2.0]])

    weight = torch.nn.Parameter(torch.tensor([[10.0]]))

    optimizer = torch.optim.SGD(
        [weight],
        lr=0.1,
        momentum=0.8
    )

    # One epoch: process one row at a time
    for i in range(len(x)):
        prediction = x[i] * weight
        loss = 0.5 * ((prediction - y[i]) ** 2).mean()

        optimizer.zero_grad()  # clear this row's gradient
        loss.backward()        # calculate this row's gradient
        optimizer.step()       # update weight after this row

        print("Weight after row", i + 1, ":", weight.item())

### What happens in this SGD code?

Row 1:

    gradient = 6
    momentum = 6
    weight = 10 - 0.1 * 6
           = 9.4

Row 2 uses the updated weight 9.4:

    gradient = 7.4
    momentum = 0.8 * 6 + 7.4
             = 12.2
    weight = 9.4 - 0.1 * 12.2
           = 8.18

Output:

    Weight after row 1: 9.4
    Weight after row 2: 8.18

---

# What PyTorch Is Doing

For each optimizer.step():

- loss.backward() calculates the current gradient.
- The optimizer combines it with the saved momentum from previous steps.
- The optimizer updates the weight.
- The momentum memory is kept for the next step.

Important:

- In the SGD code, optimizer.step() runs twice—once per row.
- In the batch code, optimizer.step() runs once after using both rows.
- zero_grad() clears the old gradient. It does NOT reset momentum.
