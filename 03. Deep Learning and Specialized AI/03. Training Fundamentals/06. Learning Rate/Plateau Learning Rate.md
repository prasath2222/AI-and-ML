# Reduce-on-Plateau Learning Rate

## 1. What Is Reduce-on-Plateau?

Reduce-on-Plateau lowers the learning rate when the model's progress stops improving.

It watches a metric, usually validation loss.

- If validation loss improves, keep the current learning rate.
- If validation loss stops improving, patience counts the checks without improvement.
- When patience is exceeded, reduce the learning rate using `factor`.

**Reduce-on-Plateau is a complete learning-rate schedule by itself.** It does not require Exponential Decay or Step Decay.

## 2. The Two Main Settings

### `patience` — When to reduce

How many checks without improvement to wait before reducing the learning rate.

### `factor` — How much to reduce

The multiplier applied to the current learning rate when the reduction happens.

`new_lr = current_lr * factor`

For example, `factor=0.1` means the new learning rate becomes one-tenth of the current learning rate.

## 3. Example

Suppose:

- Initial learning rate: `0.01`
- `patience=2`
- `factor=0.1`
- We monitor validation loss.
- Lower validation loss is better.

| Epoch | Validation loss | Learning rate | What happens? |
|---|---:|---:|---|
| 1 | 0.80 | 0.01 | Loss improves |
| 2 | 0.60 | 0.01 | Loss improves |
| 3 | 0.50 | 0.01 | Loss improves |
| 4 | 0.50 | 0.01 | First check without improvement |
| 5 | 0.50 | 0.01 | Second check without improvement |
| 6 | 0.50 | 0.001 | Patience is exceeded; reduce LR |

The reduction is:

`0.01 * 0.1 = 0.001`

**PyTorch detail:** With `patience=2`, the first two checks without improvement are allowed. The LR is reduced when the number of checks without improvement becomes greater than 2.

## 4. What Happens After the Reduction?

The scheduler keeps watching validation loss.

- If loss improves, keep the new learning rate.
- If loss stops improving again for the patience period, reduce it again.

For example:

`0.001 * 0.1 = 0.0001`

The scheduler can reduce the learning rate multiple times during training.

## 5. Does It Use Constant LR First?

Yes.

At the beginning, it uses the initial learning rate you set and keeps it unchanged until the patience condition is reached.

Example:

- Start with `0.01`
- Loss improves → keep `0.01`
- Loss stops improving → keep `0.01` while patience is counting
- Patience is exceeded → reduce to `0.001`

You do not need to use Exponential Decay or Step Decay before it.

## 6. PyTorch Example

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.1,
    patience=2
)

# After each epoch, calculate validation_loss:
scheduler.step(validation_loss)
```

- `mode="min"`: lower validation loss is better.
- `factor=0.1`: multiply the current LR by 0.1 when triggered.
- `patience=2`: allow two checks without improvement before reducing.
- `scheduler.step(validation_loss)`: give the scheduler the validation loss to monitor.

Call `scheduler.step(validation_loss)` after evaluating the validation loss.

## 7. Difference From Other Schedules

| Schedule | When does it reduce LR? |
|---|---|
| Constant LR | Does not reduce it |
| Exponential Decay | Every scheduler call |
| Step Decay | Every configured number of scheduler calls |
| Reduce-on-Plateau | When the monitored metric stops improving for the patience period |

## Final Memory Line

**Reduce-on-Plateau starts with your chosen LR, watches validation performance, waits for `patience`, then multiplies the LR by `factor`.**

- `patience` decides **when** to reduce.
- `factor` decides **how much** to reduce.

Reference: https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html