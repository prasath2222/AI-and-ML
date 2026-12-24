# Softmax Activation Function — Complete Notes

## 1. What is Softmax?

Softmax is an activation function commonly used when a model must choose **one class from several possible classes**.

Example: an image classifier must choose one answer:

- Cat
- Dog
- Bird

The model first produces a raw score for each class. These raw scores are called **logits**.

Softmax converts the logits into probabilities that add up to **1**, or **100%**.

The class with the largest probability is usually chosen as the prediction.

Remember:

- **Logit:** the model’s raw score for a class.
- **Softmax output:** the probability assigned to each class.
- **Prediction:** the class selected from those probabilities.

---

## 2. Why do we need Softmax?

Imagine a model sees a picture and produces these scores:

| Class | Raw score (logit) |
|---|---:|
| Cat | 2 |
| Dog | 1 |
| Bird | 0 |

These are scores, not probabilities.

The model gives Cat the highest score, Dog the next-highest, and Bird the lowest.

But the scores do not tell us directly:

- What probability should Cat get?
- What probability should Dog get?
- What probability should Bird get?
- How can the probabilities add up to 100%?

Softmax converts the scores into probabilities.

For these scores, the result is approximately:

| Class | Softmax probability |
|---|---:|
| Cat | 66.52% |
| Dog | 24.47% |
| Bird | 9.00% |
| **Total** | **100%** |

The model’s highest probability is Cat, so it predicts **Cat**.

---

## 3. The Softmax formula

For one class:

\[
\operatorname{Softmax}(x_i)=\frac{e^{x_i}}{\sum_j e^{x_j}}
\]

Read it as:

**The exponential of this class’s score, divided by the sum of the exponentials of all class scores.**

What each part means:

- \(x_i\) = the logit for the class we are calculating.
- \(e^{x_i}\) = e raised to that class’s logit.
- \(\sum_j e^{x_j}\) = add the exponential values for every class.
- The denominator is shared by all classes.

The important idea is:

**Each class gets its own numerator, but every class uses the same denominator.**

That shared denominator is why the probabilities add up to 1.

---

## 4. Softmax calculation — step by step

Use these logits:

- Cat = 2
- Dog = 1
- Bird = 0

We will calculate the probability for each class.

### Step 1: Calculate the exponential of each logit

Softmax uses \(e^x\).

The value of \(e\) is approximately 2.71828.

For Cat:

\[
e^2\approx7.3891
\]

For Dog:

\[
e^1\approx2.7183
\]

For Bird:

\[
e^0=1
\]

So we have:

| Class | Logit | Exponential |
|---|---:|---:|
| Cat | 2 | 7.3891 |
| Dog | 1 | 2.7183 |
| Bird | 0 | 1.0000 |

### Step 2: Add all exponential values

\[
7.3891+2.7183+1.0000=11.1074
\]

The shared denominator is approximately:

\[
11.1074
\]

### Step 3: Calculate Cat’s probability

Cat’s exponential value is `7.3891`.

Divide it by the total:

\[
P(\text{Cat})=\frac{7.3891}{11.1074}
\]

\[
P(\text{Cat})\approx0.6652
\]

Convert to a percentage:

\[
0.6652\times100\approx66.52\%
\]

### Step 4: Calculate Dog’s probability

\[
P(\text{Dog})=\frac{2.7183}{11.1074}
\]

\[
P(\text{Dog})\approx0.2447
\]

As a percentage:

\[
0.2447\times100\approx24.47\%
\]

### Step 5: Calculate Bird’s probability

\[
P(\text{Bird})=\frac{1}{11.1074}
\]

\[
P(\text{Bird})\approx0.0900
\]

As a percentage:

\[
0.0900\times100\approx9.00\%
\]

### Step 6: Check that the probabilities add up to 1

\[
0.6652+0.2447+0.0900\approx1
\]

Or as percentages:

\[
66.52\%+24.47\%+9.00\%\approx100\%
\]

Small differences can happen because we rounded the numbers.

**Final result:** Cat has the largest probability, so the model predicts Cat.

---

## 5. Why do Softmax probabilities add up to 1?

Every class uses the same denominator: the sum of all exponential values.

For our example, the denominator is:

\[
e^2+e^1+e^0
\]

The probabilities are:

\[
\frac{e^2}{e^2+e^1+e^0}
\]

\[
\frac{e^1}{e^2+e^1+e^0}
\]

\[
\frac{e^0}{e^2+e^1+e^0}
\]

When we add them, the numerator becomes the same as the denominator:

\[
\frac{e^2+e^1+e^0}{e^2+e^1+e^0}=1
\]

That is why the Softmax outputs add up to 1.

---

## 6. Softmax with equal scores

Suppose all three classes have the same logit:

- Cat = 2
- Dog = 2
- Bird = 2

Their exponential values are also equal:

\[
e^2,\ e^2,\ e^2
\]

Each probability is:

\[
\frac{e^2}{e^2+e^2+e^2}
=\frac{1}{3}
\]

So the result is:

- Cat = 33.33%
- Dog = 33.33%
- Bird = 33.33%

When all logits are equal, Softmax gives all classes equal probabilities.

---

## 7. What happens when one logit is much larger?

Suppose the logits are:

- Cat = 10
- Dog = 1
- Bird = 0

Cat’s score is much larger than the other scores.

Softmax will assign Cat a probability very close to 1, while Dog and Bird get probabilities close to 0.

The larger a class’s logit is **relative to the other logits**, the larger its Softmax probability tends to be.

Important: Softmax depends on the other class scores, not only on one score by itself.

---

## 8. Softmax versus Sigmoid

Both functions can produce values between 0 and 1, but they behave differently.

### Sigmoid

Sigmoid handles each output independently:

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

If we apply Sigmoid to logits `2`, `1`, and `0`:

- Sigmoid(2) ≈ 0.8808
- Sigmoid(1) ≈ 0.7311
- Sigmoid(0) = 0.5000

These outputs add up to:

\[
0.8808+0.7311+0.5000=2.1119
\]

That is allowed. Sigmoid does **not** require outputs to add up to 1.

### Softmax

Softmax considers all the logits together.

For logits `2`, `1`, and `0`:

- Cat ≈ 0.6652
- Dog ≈ 0.2447
- Bird ≈ 0.0900

These add up to approximately 1.

### Main difference

| Feature | Sigmoid | Softmax |
|---|---|---|
| Handles outputs | Independently | Together as a group |
| Outputs add up to 1? | Not required | Yes |
| Common use | Binary or multi-label classification | Single-label, multi-class classification |
| Can several labels be positive? | Yes | The model’s classes compete; typically one is selected |
| Example | “Is there a cat?” and “Is there a dog?” | “Is this a cat, dog, or bird?” |

---

## 9. Important difference: multi-class versus multi-label

### Multi-class classification

The example must belong to **one class** from a set.

Examples:

- Cat, dog, or bird
- Which digit is shown: 0 through 9
- Which language is spoken: English, Hindi, or Spanish

Softmax is commonly used for this setup.

### Multi-label classification

Several labels may be true at the same time.

Example: a photo may contain both a cat and a dog.

The model may answer two separate questions:

- Is there a cat?
- Is there a dog?

Each answer can independently be true or false.

Sigmoid is commonly used for this setup, with one Sigmoid output per label.

Example:

- Cat = 0.90
- Dog = 0.85
- Bird = 0.05

This is allowed for multi-label classification. The values do not need to add up to 1.

**Do not choose Softmax or Sigmoid only by counting the output neurons. Choose based on what the labels mean.**

---

## 10. Softmax is affected by the other logits

With Sigmoid, the output for a score is calculated independently.

With Softmax, changing one class’s score can change the probabilities of all classes.

Example A:

- Cat = 2
- Dog = 1
- Bird = 0

Softmax:

- Cat ≈ 66.52%
- Dog ≈ 24.47%
- Bird ≈ 9.00%

Example B: increase Dog’s score:

- Cat = 2
- Dog = 3
- Bird = 0

Now Dog has the largest score, so Dog gets the largest Softmax probability.

Cat’s probability also changes, even though Cat’s own logit stayed at `2`.

Why? Because Dog’s exponential value increases the shared denominator.

---

## 11. Adding the same number to every logit does not change Softmax

Suppose the logits are:

- Cat = 2
- Dog = 1
- Bird = 0

Now add 5 to every score:

- Cat = 7
- Dog = 6
- Bird = 5

The Softmax probabilities stay the same.

Why?

The new Cat probability is:

\[
\frac{e^{2+5}}{e^{2+5}+e^{1+5}+e^{0+5}}
\]

Using exponent rules:

\[
e^{2+5}=e^2e^5
\]

The numerator and every term in the denominator contain \(e^5\), so that common factor cancels.

The result is the same as before.

**Softmax depends on the differences between logits, not their shared offset.**

---

## 12. A practical numerical-stability trick

For very large logits, calculating \(e^x\) directly can produce extremely large numbers.

A common stable method is to subtract the largest logit from every logit before calculating Softmax.

For logits:

- Cat = 1002
- Dog = 1001
- Bird = 1000

The largest logit is `1002`.

Subtract it:

- Cat = 0
- Dog = -1
- Bird = -2

Now calculate Softmax using `0`, `-1`, and `-2`.

The probabilities are the same as Softmax of `2`, `1`, and `0`.

This avoids unnecessarily huge exponential values.

Many machine-learning libraries handle this stability step internally.

---

## 13. Softmax in a neural network

A multi-class neural network may look like:

`Input → Hidden layers → Final Linear layer → Softmax`

Suppose the model must choose between 3 classes.

The final Linear layer might be:

`nn.Linear(4, 3)`

This means:

- It receives 4 values from the previous layer.
- It produces 3 logits.
- Each logit corresponds to one class.

Softmax then converts those 3 logits into 3 probabilities.

For a batch of 8 examples, the final logits may have shape:

`[8, 3]`

That means:

- 8 examples
- 3 class scores per example

After Softmax, the shape remains `[8, 3]`.

Each row contains probabilities that add up to 1.

---

## 14. Softmax in PyTorch

### Using `torch.softmax`

```python
import torch

logits = torch.tensor([2.0, 1.0, 0.0])

probabilities = torch.softmax(logits, dim=0)

print(probabilities)
```

Approximate output:

```text
tensor([0.6652, 0.2447, 0.0900])
```

`dim=0` means Softmax is applied across the values in this one-dimensional tensor.

### Using `nn.Softmax`

```python
import torch
import torch.nn as nn

logits = torch.tensor([2.0, 1.0, 0.0])

softmax = nn.Softmax(dim=0)
probabilities = softmax(logits)

print(probabilities)
```

This performs the same operation.

---

## 15. Softmax for a batch of examples

Suppose there are 2 examples and 3 possible classes.

```python
import torch

logits = torch.tensor([
    [2.0, 1.0, 0.0],
    [0.0, 1.0, 2.0]
])

probabilities = torch.softmax(logits, dim=1)

print(probabilities)
```

Approximate output:

```text
tensor([
    [0.6652, 0.2447, 0.0900],
    [0.0900, 0.2447, 0.6652]
])
```

Each row is one example.

`dim=1` means apply Softmax across the class scores in each row.

- First example: Cat has the highest probability.
- Second example: Bird has the highest probability.

Each row adds up to approximately 1.

---

## 16. What does `dim` mean in Softmax?

`dim` tells PyTorch **which direction to apply Softmax across**.

For a tensor with shape `[batch_size, number_of_classes]`:

- `dim=1` applies Softmax across classes for each example.
- This is the common choice for a batch of classification examples.

Example shape:

`[8, 3]`

- 8 rows = 8 examples
- 3 columns = 3 classes

Use `dim=1` to make the 3 class probabilities in each row add up to 1.

For a one-dimensional tensor such as `[2.0, 1.0, 0.0]`, use `dim=0`.

---

## 17. Getting the predicted class

Softmax gives probabilities. To select the class with the largest probability, use `argmax`.

```python
import torch

logits = torch.tensor([2.0, 1.0, 0.0])

probabilities = torch.softmax(logits, dim=0)
predicted_class = torch.argmax(probabilities)

print(probabilities)
print(predicted_class)
```

The predicted class index is `0`, because the first value is the largest.

If the class mapping is:

- `0 = Cat`
- `1 = Dog`
- `2 = Bird`

The model predicts Cat.

You can also apply `argmax` directly to the logits. Softmax does not change which score is largest.

---

## 18. Softmax and Cross-Entropy Loss

For multi-class classification, a common loss is cross-entropy.

Suppose the correct class is Cat.

The target is often represented as class index `0`.

If Softmax gives Cat a high probability, the loss is small.

If Softmax gives Cat a low probability, the loss is large.

For a single correct class, the loss can be written as:

\[
L=-\log(p_{\text{correct class}})
\]

### Example A: Correct class probability is 0.8

\[
L=-\log(0.8)\approx0.2231
\]

This is a relatively small loss.

### Example B: Correct class probability is 0.1

\[
L=-\log(0.1)\approx2.3026
\]

This is a much larger loss.

The model is penalized more when it assigns a low probability to the correct class.

---

## 19. Important PyTorch detail: `CrossEntropyLoss`

PyTorch provides:

```python
nn.CrossEntropyLoss()
```

This loss expects **raw logits**, not probabilities.

It handles the Softmax-related calculation internally in a numerically stable way.

Correct pattern:

```python
import torch
import torch.nn as nn

model = nn.Linear(4, 3)
criterion = nn.CrossEntropyLoss()

inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
target = torch.tensor([0])

logits = model(inputs)
loss = criterion(logits, target)
```

Here:

- The model produces 3 logits.
- `target = 0` means the correct class is class 0.
- `CrossEntropyLoss` receives the raw logits.

Do **not** apply Softmax before `CrossEntropyLoss`.

Incorrect pattern:

```python
probabilities = torch.softmax(logits, dim=1)
loss = criterion(probabilities, target)
```

That passes probabilities where the loss expects logits.

If you want probabilities for displaying or interpreting predictions, calculate Softmax separately:

```python
probabilities = torch.softmax(logits, dim=1)
```

---

## 20. Softmax derivative — important concept

Softmax’s derivative is more involved than Sigmoid’s because each output depends on all the logits.

For Softmax output \(p_i\):

- The derivative of an output with respect to its own logit is:

\[
\frac{\partial p_i}{\partial x_i}=p_i(1-p_i)
\]

- The derivative of one output with respect to a different class’s logit is:

\[
\frac{\partial p_i}{\partial x_j}=-p_ip_j
\]

when \(i\ne j\).

The important meaning:

**Changing one class’s logit can affect the probabilities of the other classes.**

You usually do not need to calculate these derivatives by hand when training a model in PyTorch. Autograd calculates them.

---

## 21. Common mistakes

1. **Thinking Softmax chooses the class by itself.**  
   Softmax produces probabilities. The largest probability is usually selected as the prediction.

2. **Thinking the logits must already be probabilities.**  
   Logits can be any real numbers, including negative numbers.

3. **Thinking Softmax outputs do not need to add up to 1.**  
   For one group of classes, they add up to 1, apart from tiny rounding differences.

4. **Using Softmax when multiple labels can independently be true.**  
   Sigmoid is often more suitable for multi-label classification.

5. **Applying Softmax before `CrossEntropyLoss`.**  
   Give `CrossEntropyLoss` raw logits.

6. **Using the wrong `dim`.**  
   For a batch shaped `[batch_size, number_of_classes]`, apply Softmax across the class dimension, usually `dim=1`.

7. **Thinking Softmax probabilities are automatically perfectly reliable.**  
   They are model-estimated probabilities. Their real-world reliability depends on the model and data.

---

## 22. Quick comparison

| Question | Sigmoid | Softmax |
|---|---|---|
| What does it do? | Converts each score independently | Converts a group of scores together |
| Output range | Each value is between 0 and 1 | Each value is between 0 and 1 |
| Must outputs add up to 1? | No | Yes, across the selected class dimension |
| Typical task | Binary or multi-label classification | Single-label multi-class classification |
| Example | “Is there a cat?” and “Is there a dog?” | “Is this a cat, dog, or bird?” |
| Common PyTorch loss pairing | `BCEWithLogitsLoss` | `CrossEntropyLoss` |

---

## 23. What you should remember

- Softmax takes several raw class scores, called logits.
- It calculates the exponential of each score.
- It divides each exponential by the sum of all exponentials.
- The resulting probabilities add up to 1.
- A higher logit relative to the others generally means a higher Softmax probability.
- Softmax is commonly used when exactly one class should be selected.
- Sigmoid handles outputs independently and is commonly used when labels can independently be true or false.
- In PyTorch, `CrossEntropyLoss` expects raw logits; do not apply Softmax before it.
- For a batch shaped `[batch_size, number_of_classes]`, Softmax is commonly applied with `dim=1`.

---

## 24. Practice calculations

Use logits:

- Cat = 2
- Dog = 1
- Bird = 0

1. Calculate \(e^2\), \(e^1\), and \(e^0\).
2. Add the three exponential values.
3. Calculate Cat’s Softmax probability.
4. Calculate Dog’s Softmax probability.
5. Calculate Bird’s Softmax probability.
6. Check whether the three probabilities add up to approximately 1.
7. Which class does the model predict?
8. Why do the Softmax probabilities change when one class’s logit changes?
9. What is the main difference between Sigmoid and Softmax?
10. Why should raw logits be passed to PyTorch’s `CrossEntropyLoss`?

We can solve these calculations one at a time, starting with the exponential values.
