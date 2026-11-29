# 13. Model Evaluation

## 1. What is Model Evaluation?

Model evaluation is the process of measuring how well a trained machine learning model performs.

We evaluate a model to understand:

- How accurate its predictions are.
- How much error it makes.
- Whether it performs well on unseen data.
- Whether it is suitable for the task.

---

## 2. Evaluating Predictions

Suppose a model predicts house prices.

| Actual Price | Predicted Price |
|---:|---:|
| 100,000 | 110,000 |
| 200,000 | 190,000 |
| 300,000 | 310,000 |

We compare the model's predictions with the actual values.

The difference between the actual value and prediction represents prediction error.

---

## 3. Mean Squared Error (MSE)

MSE measures the average of squared prediction errors.

```python
import torch

predictions = torch.tensor([10.0, 20.0, 30.0])

targets = torch.tensor([12.0, 18.0, 33.0])

mse = torch.mean((predictions - targets) ** 2)

print(mse)
```

Output:

```text
tensor(5.6667)
```

### What happens?

1. Compare predictions with actual values.
2. Calculate the errors.
3. Square the errors.
4. Calculate their average.

<text color="success">Lower MSE generally means smaller prediction errors.</text>

---

## 4. Mean Absolute Error (MAE)

MAE measures the average absolute difference between predictions and actual values.

```python
import torch

predictions = torch.tensor([10.0, 20.0, 30.0])

targets = torch.tensor([12.0, 18.0, 33.0])

mae = torch.mean(torch.abs(predictions - targets))

print(mae)
```

Output:

```text
tensor(2.3333)
```

MAE measures the average error without squaring it.

---

## 5. Evaluating a Neural Network

We can evaluate a neural network using validation data.

```python
model.eval()

total_loss = 0

with torch.no_grad():

    for batch_X, batch_y in val_loader:

        prediction = model(batch_X)

        loss = loss_function(prediction, batch_y)

        total_loss += loss.item()

average_loss = total_loss / len(val_loader)

print("Validation Loss:", average_loss)
```

### Explanation

- `model.eval()` switches the model into evaluation mode.
- `torch.no_grad()` disables gradient tracking.
- `val_loader` supplies validation data.
- `model(batch_X)` generates predictions.
- `loss_function()` measures prediction error.
- `loss.item()` converts the loss tensor into a Python number.
- `total_loss` accumulates the batch losses.
- `average_loss` calculates the average of those batch losses.

<text color="warning">This calculation averages batch losses equally. If the batches have different sizes, such as a smaller final batch, this is not necessarily the exact sample-weighted average loss.</text>

---

## 6. Regression Metrics

Regression models predict numerical values.

Common regression metrics include:

| Metric | Purpose |
|---|---|
| MSE | Average squared prediction error |
| MAE | Average absolute prediction error |
| RMSE | Square root of MSE |
| R² Score | Measures how well the model explains variation in target values |

---

## 7. Classification Metrics

Classification models predict categories.

For example:

- Cat
- Dog
- Spam
- Not Spam
- Fraud
- Not Fraud

Common classification metrics include:

| Metric | Purpose |
|---|---|
| Accuracy | Percentage of correct predictions |
| Precision | How many predicted positives were actually positive |
| Recall | How many actual positives were correctly identified |
| F1 Score | Combines precision and recall |

These metrics are commonly used when evaluating classification models.

---

## 8. Training Loss vs Validation Loss

### Training Loss

Measures the model's error on the training data.

### Validation Loss

Measures the model's error on validation data.

Comparing these losses helps us understand how the model is learning.

| Situation | Possible Interpretation |
|---|---|
| Both losses decrease | Model is learning |
| Training loss decreases but validation loss increases | Possible overfitting |
| Both losses remain high | Possible underfitting |
| Validation loss remains low | Model may generalize well, but further testing is still important |

---

## 9. Summary

- Model evaluation measures model performance.
- Predictions are compared with actual targets.
- MSE measures squared errors.
- MAE measures absolute errors.
- RMSE is the square root of MSE.
- R² measures how well the model explains target variation.
- Classification models use metrics such as accuracy, precision, recall, and F1.
- Validation data helps evaluate a model during development.
- Comparing training and validation loss helps identify possible overfitting and underfitting.
