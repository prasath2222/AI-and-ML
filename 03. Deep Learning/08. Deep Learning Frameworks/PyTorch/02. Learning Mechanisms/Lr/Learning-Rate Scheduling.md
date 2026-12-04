\# Learning-Rate Scheduling — Detailed Notes, Calculations, Scratch Python, and PyTorch



\## 1. First, what is the learning rate?



During training, the model has weights. The optimizer changes those weights to reduce the model’s error.



For simple Gradient Descent:



&#x20;   new\_weight = old\_weight - learning\_rate \* gradient



The gradient tells us which direction to move and how strongly the error changes with the weight.



The learning rate controls how much of that gradient-based update is applied.



Example:



&#x20;   old\_weight = 10

&#x20;   gradient = 4

&#x20;   learning\_rate = 0.1



&#x20;   update = learning\_rate \* gradient

&#x20;           = 0.1 \* 4

&#x20;           = 0.4



&#x20;   new\_weight = 10 - 0.4

&#x20;              = 9.6



If the learning rate were 0.01:



&#x20;   update = 0.01 \* 4

&#x20;           = 0.04



&#x20;   new\_weight = 10 - 0.04

&#x20;              = 9.96



The learning rate does not directly say how many percentage points the weight changes. It scales the optimizer’s update.



For Momentum or Adam, the optimizer first uses its own calculations and memory to form an update. The learning rate scales that update.



\---



\## 2. What is learning-rate scheduling?



A learning-rate schedule is a rule for changing the learning rate during training.



Instead of keeping one learning rate for the entire training process, we may use different values at different stages.



Example:



&#x20;   Start with learning\_rate = 0.1



&#x20;   Later:

&#x20;       learning\_rate = 0.05



&#x20;   Later:

&#x20;       learning\_rate = 0.025



The learning rate changes according to a chosen schedule.



Important:



\- Scheduling changes the learning rate.

\- It does not directly set the weight.

\- The optimizer still calculates gradients and updates weights.

\- A schedule is a rule we choose and test, not a universal law.



\---



\## 3. What are epochs and steps?



An epoch means the model has processed the entire training dataset once.



Suppose the dataset has 100 rows.



If the model processes all 100 rows once, that is one epoch.



A training step usually means one optimizer update.



\### Batch Gradient Descent



If the entire dataset is one batch:



&#x20;   100 rows

&#x20;       ↓

&#x20;   calculate one batch gradient

&#x20;       ↓

&#x20;   optimizer updates weights once



That is one optimizer step per epoch.



\### Mini-batch Gradient Descent



Suppose there are 100 rows and batch size is 20.



&#x20;   100 rows / 20 rows per batch = 5 batches



The model performs 5 optimizer updates per epoch.



\### SGD



If the model processes one row per batch:



&#x20;   100 rows / 1 row per batch = 100 updates per epoch



So, an epoch is a full pass through the data, while a step is an optimizer update.



A schedule may change the learning rate by epoch or by optimizer step. We must know which one the schedule uses.



\---



\## 4. Why change the learning rate?



A learning rate that works well at the beginning may not work as well later.



\### Larger learning rate



A larger learning rate creates larger updates, assuming the optimizer’s calculated update is the same.



Possible benefit:



\- The model may make faster progress early in training.



Possible problem:



\- Updates may jump around too much.

\- The loss may fluctuate or increase.

\- Training may become unstable.



\### Smaller learning rate



A smaller learning rate creates smaller updates, assuming the optimizer’s calculated update is the same.



Possible benefit:



\- The model can make more careful adjustments later.



Possible problem:



\- Training may become very slow.

\- The model may make little progress within the available training time.



\### Important correction



We do not reduce the learning rate because the weight itself has become small.



We reduce it because we want to change the size of the optimizer’s updates as training progresses.



\---



\## 5. How do we choose the starting learning rate?



There is no single correct starting learning rate for every model and dataset.



A practical approach is to test several candidate values.



For example:



&#x20;   0.1

&#x20;   0.01

&#x20;   0.001



Train each candidate for a short, comparable run and observe the loss.



\### Case A — Learning rate may be too high



Example training loss:



&#x20;   Epoch 1: 2.0

&#x20;   Epoch 2: 8.5

&#x20;   Epoch 3: 3.1

&#x20;   Epoch 4: 12.0



The loss is jumping around and becoming much larger.



This can indicate that the learning rate is too high, although other problems can also cause unstable loss.



Try a smaller learning rate.



\### Case B — Learning rate may be too low



Example training loss:



&#x20;   Epoch 1: 2.00

&#x20;   Epoch 2: 1.99

&#x20;   Epoch 3: 1.98

&#x20;   Epoch 4: 1.97



The loss is decreasing very slowly.



The learning rate may be too low. Try a larger value and compare.



\### Case C — Learning rate appears useful



Example training loss:



&#x20;   Epoch 1: 2.0

&#x20;   Epoch 2: 1.4

&#x20;   Epoch 3: 1.0

&#x20;   Epoch 4: 0.8



The loss is decreasing steadily.



This learning rate may be a reasonable candidate. Also check validation performance, not only training loss.



These patterns are clues, not guaranteed diagnoses.



\---



\## 6. How do we choose when to reduce the learning rate?



We do not always reduce it after 2 epochs.



The timing is a setting we choose.



Possible approaches:



1\. Reduce it after a fixed number of epochs.

2\. Reduce it when validation loss stops improving.

3\. Use a schedule that gradually changes it throughout training.

4\. Use a schedule that first increases it and later decreases it.



The correct choice depends on the model, dataset, optimizer, and training results.



\---



\## 7. How do we choose how much to reduce it?



We choose a reduction factor.



For example:



&#x20;   learning\_rate = learning\_rate \* 0.5



This means the new learning rate is half the previous value.



Another example:



&#x20;   learning\_rate = learning\_rate \* 0.1



This means the new learning rate is one-tenth of the previous value.



Dividing by 2 is the same as multiplying by 0.5.



Dividing by 10 is the same as multiplying by 0.1.



Neither one is mandatory. They are different schedule settings to test.



\---



\# PART A — STEP DECAY



\## 8. What is step decay?



Step decay keeps the learning rate constant for a chosen number of epochs, then reduces it suddenly.



For example, choose:



&#x20;   starting\_learning\_rate = 0.1

&#x20;   reduce\_every = 2 epochs

&#x20;   reduction\_factor = 0.5



This means:



\- Use 0.1 for the first 2 epochs.

\- Then multiply it by 0.5.

\- Use the new value for the next 2 epochs.

\- Repeat.



\## 9. Step-decay calculation



Starting learning rate:



&#x20;   LR = 0.1



Reduction factor:



&#x20;   factor = 0.5



Reduce after every 2 epochs.



\### Epochs 1 and 2



&#x20;   LR = 0.1



No reduction has happened yet.



\### After Epoch 2



&#x20;   new\_LR = old\_LR \* factor

&#x20;           = 0.1 \* 0.5

&#x20;           = 0.05



\### Epochs 3 and 4



&#x20;   LR = 0.05



\### After Epoch 4



&#x20;   new\_LR = 0.05 \* 0.5

&#x20;           = 0.025



\### Epochs 5 and 6



&#x20;   LR = 0.025



\### Schedule table



&#x20;   Epoch 1: 0.1

&#x20;   Epoch 2: 0.1

&#x20;   Epoch 3: 0.05

&#x20;   Epoch 4: 0.05

&#x20;   Epoch 5: 0.025

&#x20;   Epoch 6: 0.025



The learning rate changes after every 2 epochs.



\## 10. Step-decay formula



Let:



&#x20;   initial\_lr = starting learning rate

&#x20;   factor = reduction multiplier

&#x20;   interval = number of epochs between reductions

&#x20;   epoch = current epoch, starting from 0



Then:



&#x20;   number\_of\_reductions = epoch // interval



&#x20;   current\_lr = initial\_lr \* factor \*\* number\_of\_reductions



For the example:



&#x20;   initial\_lr = 0.1

&#x20;   factor = 0.5

&#x20;   interval = 2



At epoch index 0:



&#x20;   reductions = 0 // 2 = 0

&#x20;   LR = 0.1 \* 0.5 \*\* 0

&#x20;      = 0.1



At epoch index 1:



&#x20;   reductions = 1 // 2 = 0

&#x20;   LR = 0.1 \* 0.5 \*\* 0

&#x20;      = 0.1



At epoch index 2:



&#x20;   reductions = 2 // 2 = 1

&#x20;   LR = 0.1 \* 0.5 \*\* 1

&#x20;      = 0.05



At epoch index 4:



&#x20;   reductions = 4 // 2 = 2

&#x20;   LR = 0.1 \* 0.5 \*\* 2

&#x20;      = 0.025



\---



\# PART B — CALCULATING WEIGHT UPDATES WITH A SCHEDULE



\## 11. Example using Gradient Descent



Suppose:



&#x20;   starting\_weight = 10

&#x20;   gradient = 4



The schedule is:



&#x20;   Epochs 1 and 2: LR = 0.1

&#x20;   Epochs 3 and 4: LR = 0.05



For this simple calculation, assume the gradient stays equal to 4 at every step.



\### Epoch 1



&#x20;   update = LR \* gradient

&#x20;           = 0.1 \* 4

&#x20;           = 0.4



&#x20;   new\_weight = 10 - 0.4

&#x20;              = 9.6



\### Epoch 2



The learning rate is still 0.1.



&#x20;   update = 0.1 \* 4

&#x20;           = 0.4



&#x20;   new\_weight = 9.6 - 0.4

&#x20;              = 9.2



\### Epoch 3



The schedule has reduced LR to 0.05.



&#x20;   update = 0.05 \* 4

&#x20;           = 0.2



&#x20;   new\_weight = 9.2 - 0.2

&#x20;              = 9.0



\### Epoch 4



&#x20;   update = 0.05 \* 4

&#x20;           = 0.2



&#x20;   new\_weight = 9.0 - 0.2

&#x20;              = 8.8



\### Calculation table



&#x20;   Epoch | LR   | Gradient | Update | Weight

&#x20;   ------|------|----------|--------|-------

&#x20;   Start | —    | —        | —      | 10.0

&#x20;   1     | 0.1  | 4        | 0.4    | 9.6

&#x20;   2     | 0.1  | 4        | 0.4    | 9.2

&#x20;   3     | 0.05 | 4        | 0.2    | 9.0

&#x20;   4     | 0.05 | 4        | 0.2    | 8.8



The gradient was held constant only to make the calculation easy to follow. In real training, the gradient usually changes after the weight changes.



\---



\# PART C — OTHER COMMON SCHEDULES



\## 12. Exponential decay



Exponential decay reduces the learning rate gradually rather than waiting for a sudden step.



A simple formula is:



&#x20;   current\_lr = initial\_lr \* decay\_rate \*\* epoch



Example:



&#x20;   initial\_lr = 0.1

&#x20;   decay\_rate = 0.9



Epoch 0:



&#x20;   LR = 0.1 \* 0.9 \*\* 0

&#x20;      = 0.1



Epoch 1:



&#x20;   LR = 0.1 \* 0.9 \*\* 1

&#x20;      = 0.09



Epoch 2:



&#x20;   LR = 0.1 \* 0.9 \*\* 2

&#x20;      = 0.081



Epoch 3:



&#x20;   LR = 0.1 \* 0.9 \*\* 3

&#x20;      = 0.0729



The learning rate decreases by 10% each epoch in this example.



The 0.9 value is a chosen setting, not a universal value.



\## 13. Reduce-on-plateau



This schedule watches a metric, often validation loss.



It reduces the learning rate when the metric has stopped improving for a chosen number of checks.



Example settings:



&#x20;   starting\_lr = 0.1

&#x20;   factor = 0.5

&#x20;   patience = 2



Suppose validation loss is:



&#x20;   Check 1: 0.80

&#x20;   Check 2: 0.70

&#x20;   Check 3: 0.70

&#x20;   Check 4: 0.71

&#x20;   Check 5: 0.70



The validation loss improved at Check 2.



After that, it did not improve for several checks. If the chosen patience rule is met, the scheduler reduces LR:



&#x20;   new\_lr = 0.1 \* 0.5

&#x20;           = 0.05



Important:



\- The scheduler needs a metric to monitor.

\- It usually monitors validation loss, not training loss.

\- The exact moment of reduction depends on the patience and threshold settings.

\- It does not automatically know the best possible learning rate.



\## 14. Cosine decay



Cosine decay gradually reduces the learning rate along a cosine-shaped curve.



A common formula is:



&#x20;   lr = minimum\_lr

&#x20;        + 0.5 \* (initial\_lr - minimum\_lr)

&#x20;        \* (1 + cos(pi \* progress))



Where:



&#x20;   progress = 0 at the start

&#x20;   progress = 1 at the end



Example:



&#x20;   initial\_lr = 0.1

&#x20;   minimum\_lr = 0.0



At the start:



&#x20;   progress = 0

&#x20;   cos(0) = 1



&#x20;   lr = 0 + 0.5 \* (0.1 - 0) \* (1 + 1)

&#x20;      = 0.1



Halfway:



&#x20;   progress = 0.5

&#x20;   cos(pi \* 0.5) = 0



&#x20;   lr = 0 + 0.5 \* 0.1 \* (1 + 0)

&#x20;      = 0.05



At the end:



&#x20;   progress = 1

&#x20;   cos(pi) = -1



&#x20;   lr = 0 + 0.5 \* 0.1 \* (1 - 1)

&#x20;      = 0



The learning rate decreases smoothly from 0.1 to 0.



In practice, we often choose a nonzero minimum learning rate.



\## 15. Warm-up followed by decay



Some training setups start with a small learning rate, increase it gradually, and then reduce it later.



The increasing beginning is called warm-up.



Example:



&#x20;   Step 1: 0.01

&#x20;   Step 2: 0.02

&#x20;   Step 3: 0.03

&#x20;   Step 4: 0.04

&#x20;   Step 5: 0.05



After warm-up, the schedule may use step decay, cosine decay, or another rule.



Warm-up can help some training setups avoid very large early updates. It is not required for every model.



\---



\# PART D — SCRATCH PYTHON CODE



\## 16. Scratch code: step decay by epoch



This code changes the learning rate every 2 epochs.



&#x20;   initial\_lr = 0.1

&#x20;   factor = 0.5

&#x20;   interval = 2



&#x20;   for epoch in range(6):

&#x20;       number\_of\_reductions = epoch // interval

&#x20;       learning\_rate = initial\_lr \* (factor \*\* number\_of\_reductions)



&#x20;       print(

&#x20;           "Epoch:", epoch + 1,

&#x20;           "Learning rate:", learning\_rate

&#x20;       )



Expected output:



&#x20;   Epoch: 1 Learning rate: 0.1

&#x20;   Epoch: 2 Learning rate: 0.1

&#x20;   Epoch: 3 Learning rate: 0.05

&#x20;   Epoch: 4 Learning rate: 0.05

&#x20;   Epoch: 5 Learning rate: 0.025

&#x20;   Epoch: 6 Learning rate: 0.025



\## 17. Scratch code: step decay with weight updates



This uses a simple model:



&#x20;   prediction = weight \* x

&#x20;   gradient = (prediction - y) \* x



The learning rate changes every 2 epochs.



&#x20;   x = 1

&#x20;   y = 5



&#x20;   weight = 10



&#x20;   initial\_lr = 0.1

&#x20;   factor = 0.5

&#x20;   interval = 2



&#x20;   for epoch in range(6):

&#x20;       # Choose this epoch's learning rate

&#x20;       number\_of\_reductions = epoch // interval

&#x20;       learning\_rate = initial\_lr \* (factor \*\* number\_of\_reductions)



&#x20;       # Make prediction using current weight

&#x20;       prediction = weight \* x



&#x20;       # Calculate gradient

&#x20;       gradient = (prediction - y) \* x



&#x20;       # Calculate update

&#x20;       update = learning\_rate \* gradient



&#x20;       # Update weight

&#x20;       weight = weight - update



&#x20;       print(

&#x20;           "Epoch:", epoch + 1,

&#x20;           "LR:", learning\_rate,

&#x20;           "Gradient:", gradient,

&#x20;           "Update:", update,

&#x20;           "Weight:", weight

&#x20;       )



Notice that the gradient is recalculated each epoch because the weight changes.



\## 18. Scratch code: exponential decay



&#x20;   initial\_lr = 0.1

&#x20;   decay\_rate = 0.9



&#x20;   for epoch in range(6):

&#x20;       learning\_rate = initial\_lr \* (decay\_rate \*\* epoch)



&#x20;       print(

&#x20;           "Epoch:", epoch + 1,

&#x20;           "Learning rate:", learning\_rate

&#x20;       )



Expected learning rates:



&#x20;   0.1

&#x20;   0.09

&#x20;   0.081

&#x20;   0.0729

&#x20;   0.06561

&#x20;   0.059049



\## 19. Scratch code: reduce when validation loss plateaus



This is a simplified demonstration. It reduces LR after 2 consecutive checks without improvement.



&#x20;   learning\_rate = 0.1

&#x20;   factor = 0.5

&#x20;   patience = 2



&#x20;   validation\_losses = \[0.8, 0.7, 0.7, 0.71, 0.70, 0.65]



&#x20;   best\_loss = float("inf")

&#x20;   checks\_without\_improvement = 0



&#x20;   for check, validation\_loss in enumerate(validation\_losses, start=1):



&#x20;       if validation\_loss < best\_loss:

&#x20;           best\_loss = validation\_loss

&#x20;           checks\_without\_improvement = 0

&#x20;       else:

&#x20;           checks\_without\_improvement += 1



&#x20;       if checks\_without\_improvement >= patience:

&#x20;           learning\_rate = learning\_rate \* factor

&#x20;           checks\_without\_improvement = 0



&#x20;       print(

&#x20;           "Check:", check,

&#x20;           "Validation loss:", validation\_loss,

&#x20;           "Learning rate:", learning\_rate

&#x20;       )



This is a teaching version. Real scheduler implementations may include additional rules, such as a minimum learning rate and a threshold for deciding whether improvement occurred.



\---



\# PART E — PYTORCH



\## 20. How PyTorch scheduling works



PyTorch separates the optimizer from the scheduler.



The optimizer updates the model parameters.



The scheduler changes the optimizer’s learning rate.



Typical order for an epoch-based schedule:



&#x20;   train for one epoch

&#x20;   optimizer.step() happens during training

&#x20;   scheduler.step() changes LR according to its rule



The scheduler does not replace the optimizer.



\## 21. PyTorch StepLR



StepLR reduces the learning rate after a chosen number of scheduler steps.



Example:



&#x20;   import torch



&#x20;   model = torch.nn.Linear(1, 1)



&#x20;   optimizer = torch.optim.SGD(

&#x20;       model.parameters(),

&#x20;       lr=0.1

&#x20;   )



&#x20;   scheduler = torch.optim.lr\_scheduler.StepLR(

&#x20;       optimizer,

&#x20;       step\_size=2,

&#x20;       gamma=0.5

&#x20;   )



Meaning:



&#x20;   step\_size = 2

&#x20;       Reduce LR every 2 scheduler steps.



&#x20;   gamma = 0.5

&#x20;       Multiply LR by 0.5 each time.



Training loop:



&#x20;   for epoch in range(6):

&#x20;       # Your training batches go here.

&#x20;       # Each batch calculates loss, calls backward(),

&#x20;       # and calls optimizer.step().



&#x20;       scheduler.step()



&#x20;       current\_lr = optimizer.param\_groups\[0]\["lr"]

&#x20;       print("Epoch:", epoch + 1, "LR:", current\_lr)



Expected epoch-level learning rates after scheduler.step():



&#x20;   Epoch 1: 0.1

&#x20;   Epoch 2: 0.05

&#x20;   Epoch 3: 0.05

&#x20;   Epoch 4: 0.025

&#x20;   Epoch 5: 0.025

&#x20;   Epoch 6: 0.0125



The displayed values are the LR after each scheduler step. If you want the LR to remain at 0.1 for the first two complete epochs and then become 0.05 for Epoch 3, be careful about whether you call the scheduler before or after the epoch’s training. The scheduler’s step timing determines which epoch uses each value.



\## 22. PyTorch StepLR with explicit training structure



&#x20;   import torch



&#x20;   model = torch.nn.Linear(1, 1)



&#x20;   optimizer = torch.optim.SGD(

&#x20;       model.parameters(),

&#x20;       lr=0.1

&#x20;   )



&#x20;   scheduler = torch.optim.lr\_scheduler.StepLR(

&#x20;       optimizer,

&#x20;       step\_size=2,

&#x20;       gamma=0.5

&#x20;   )



&#x20;   for epoch in range(6):



&#x20;       # -------------------------

&#x20;       # Training for this epoch

&#x20;       # -------------------------

&#x20;       for x\_batch, y\_batch in train\_loader:

&#x20;           prediction = model(x\_batch)

&#x20;           loss = loss\_function(prediction, y\_batch)



&#x20;           optimizer.zero\_grad()

&#x20;           loss.backward()

&#x20;           optimizer.step()



&#x20;       # Change LR after completing this epoch

&#x20;       scheduler.step()



&#x20;       print(

&#x20;           "Finished epoch:", epoch + 1,

&#x20;           "Next epoch LR:", optimizer.param\_groups\[0]\["lr"]

&#x20;       )



The scheduler changes the LR for the next training period.



\## 23. PyTorch ExponentialLR



&#x20;   import torch



&#x20;   model = torch.nn.Linear(1, 1)



&#x20;   optimizer = torch.optim.SGD(

&#x20;       model.parameters(),

&#x20;       lr=0.1

&#x20;   )



&#x20;   scheduler = torch.optim.lr\_scheduler.ExponentialLR(

&#x20;       optimizer,

&#x20;       gamma=0.9

&#x20;   )



&#x20;   for epoch in range(6):

&#x20;       # Train for one epoch here.



&#x20;       scheduler.step()



&#x20;       print(

&#x20;           "Epoch:", epoch + 1,

&#x20;           "Next LR:", optimizer.param\_groups\[0]\["lr"]

&#x20;       )



The learning rate is multiplied by 0.9 each time scheduler.step() is called.



\## 24. PyTorch ReduceLROnPlateau



This scheduler needs a metric, such as validation loss.



&#x20;   import torch



&#x20;   model = torch.nn.Linear(1, 1)



&#x20;   optimizer = torch.optim.Adam(

&#x20;       model.parameters(),

&#x20;       lr=0.001

&#x20;   )



&#x20;   scheduler = torch.optim.lr\_scheduler.ReduceLROnPlateau(

&#x20;       optimizer,

&#x20;       mode="min",

&#x20;       factor=0.5,

&#x20;       patience=2

&#x20;   )



&#x20;   for epoch in range(10):



&#x20;       # Train for one epoch here.



&#x20;       # Calculate validation loss after the epoch.

&#x20;       validation\_loss = evaluate\_validation\_loss(model)



&#x20;       # Pass the monitored metric to the scheduler.

&#x20;       scheduler.step(validation\_loss)



&#x20;       print(

&#x20;           "Epoch:", epoch + 1,

&#x20;           "Validation loss:", validation\_loss,

&#x20;           "LR:", optimizer.param\_groups\[0]\["lr"]

&#x20;       )



Meaning:



&#x20;   mode="min"

&#x20;       Lower validation loss is better.



&#x20;   factor=0.5

&#x20;       When reduction is triggered, multiply LR by 0.5.



&#x20;   patience=2

&#x20;       Allow two checks without improvement before reducing LR,

&#x20;       according to the scheduler's rule.



Unlike StepLR, ReduceLROnPlateau does not reduce LR merely because a fixed number of epochs has passed. It reacts to the monitored metric.



\## 25. PyTorch CosineAnnealingLR



&#x20;   import torch



&#x20;   model = torch.nn.Linear(1, 1)



&#x20;   optimizer = torch.optim.Adam(

&#x20;       model.parameters(),

&#x20;       lr=0.001

&#x20;   )



&#x20;   scheduler = torch.optim.lr\_scheduler.CosineAnnealingLR(

&#x20;       optimizer,

&#x20;       T\_max=10,

&#x20;       eta\_min=0.0001

&#x20;   )



&#x20;   for epoch in range(10):

&#x20;       # Train for one epoch here.



&#x20;       scheduler.step()



&#x20;       print(

&#x20;           "Epoch:", epoch + 1,

&#x20;           "Next LR:", optimizer.param\_groups\[0]\["lr"]

&#x20;       )



Meaning:



&#x20;   T\_max=10

&#x20;       The cosine schedule is configured over 10 scheduler steps.



&#x20;   eta\_min=0.0001

&#x20;       The minimum learning rate for the schedule.



The learning rate gradually moves from the starting value toward eta\_min.



\---



\# PART F — LEARNING-RATE SCHEDULING WITH ADAM



\## 26. Does scheduling work with Adam?



Yes.



Adam calculates its own update using its two memories:



&#x20;   m = first-moment memory

&#x20;   v = second-moment memory



Then Adam uses the learning rate to scale its parameter update.



Simplified Adam update:



&#x20;   parameter\_update = learning\_rate \* adam\_direction



&#x20;   new\_weight = old\_weight - parameter\_update



The schedule changes the learning rate used by Adam. It does not replace Adam’s m and v calculations.



\## 27. Scratch Adam with a changing learning rate



This simplified code leaves out Adam’s bias correction.



&#x20;   x = 1

&#x20;   y = 5



&#x20;   weight = 10



&#x20;   beta1 = 0.8

&#x20;   beta2 = 0.5



&#x20;   m = 0

&#x20;   v = 0



&#x20;   initial\_lr = 0.1

&#x20;   factor = 0.5

&#x20;   interval = 2



&#x20;   for epoch in range(6):



&#x20;       # Choose the learning rate for this epoch

&#x20;       number\_of\_reductions = epoch // interval

&#x20;       learning\_rate = initial\_lr \* (factor \*\* number\_of\_reductions)



&#x20;       # Calculate prediction and gradient

&#x20;       prediction = weight \* x

&#x20;       gradient = (prediction - y) \* x



&#x20;       # Update Adam's first memory

&#x20;       m = beta1 \* m + (1 - beta1) \* gradient



&#x20;       # Update Adam's second memory

&#x20;       v = beta2 \* v + (1 - beta2) \* (gradient \*\* 2)



&#x20;       # Simplified Adam direction, without bias correction

&#x20;       adam\_direction = m / (v \*\* 0.5)



&#x20;       # Apply scheduled learning rate

&#x20;       weight = weight - learning\_rate \* adam\_direction



&#x20;       print(

&#x20;           "Epoch:", epoch + 1,

&#x20;           "LR:", learning\_rate,

&#x20;           "Gradient:", gradient,

&#x20;           "m:", m,

&#x20;           "v:", v,

&#x20;           "Weight:", weight

&#x20;       )



What changes each epoch?



\- The gradient is recalculated.

\- Adam’s m memory is updated.

\- Adam’s v memory is updated.

\- The schedule chooses the learning rate.

\- Adam uses that learning rate to update the weight.



The schedule does not reset m or v.



\## 28. PyTorch Adam with StepLR



&#x20;   import torch



&#x20;   model = torch.nn.Linear(1, 1)



&#x20;   optimizer = torch.optim.Adam(

&#x20;       model.parameters(),

&#x20;       lr=0.001

&#x20;   )



&#x20;   scheduler = torch.optim.lr\_scheduler.StepLR(

&#x20;       optimizer,

&#x20;       step\_size=5,

&#x20;       gamma=0.5

&#x20;   )



&#x20;   for epoch in range(20):



&#x20;       # Train the model for one epoch.

&#x20;       for x\_batch, y\_batch in train\_loader:

&#x20;           prediction = model(x\_batch)

&#x20;           loss = loss\_function(prediction, y\_batch)



&#x20;           optimizer.zero\_grad()

&#x20;           loss.backward()

&#x20;           optimizer.step()



&#x20;       # Reduce LR according to the schedule.

&#x20;       scheduler.step()



&#x20;       print(

&#x20;           "Epoch:", epoch + 1,

&#x20;           "Adam learning rate:", optimizer.param\_groups\[0]\["lr"]

&#x20;       )



Here:



&#x20;   Initial LR = 0.001

&#x20;   Every 5 scheduler steps, LR is multiplied by 0.5.



Adam continues to maintain its internal memories while the learning rate changes.



\---



\# PART G — IMPORTANT PRACTICAL POINTS



\## 29. Learning rate and schedule are separate choices



You choose:



&#x20;   1. Starting learning rate

&#x20;   2. Schedule type

&#x20;   3. When the schedule changes LR

&#x20;   4. How much LR changes

&#x20;   5. Minimum LR, if the schedule uses one



These choices are tested using training and validation results.



\## 30. Do not choose a schedule only by training loss



Training loss tells you how well the model fits the training data.



Validation loss tells you how well it performs on data not used for the weight updates.



A schedule may lower training loss while validation performance gets worse.



So, when deciding whether a schedule helps, compare:



&#x20;   training loss

&#x20;   validation loss

&#x20;   relevant validation metrics



\## 31. Scheduler timing matters



A scheduler may be stepped:



&#x20;   once per epoch



or:



&#x20;   once per optimizer step



If the scheduler is stepped once per batch, a setting such as step\_size=5 means 5 scheduler steps—not 5 epochs.



If there are 100 batches per epoch:



&#x20;   5 scheduler steps = 5 batches

&#x20;   500 scheduler steps = 5 epochs



Always check whether the schedule is defined in epochs or optimizer steps.



\## 32. Common mistakes



\### Mistake 1 — Assuming LR must always decrease



Some schedules increase LR during warm-up before decreasing it.



\### Mistake 2 — Assuming divide by 10 is mandatory



The reduction factor is a setting. We test different values.



\### Mistake 3 — Assuming every schedule changes after 2 epochs



The timing is a setting. Some schedules change every epoch, some every several epochs, and some react to validation performance.



\### Mistake 4 — Thinking the scheduler updates weights



The optimizer updates weights. The scheduler changes the optimizer’s learning rate.



\### Mistake 5 — Resetting Adam’s memories when LR changes



Changing the learning rate does not normally reset Adam’s m and v memories.



\### Mistake 6 — Calling a metric-based scheduler without a metric



ReduceLROnPlateau needs the monitored metric passed to scheduler.step(), such as validation loss.



\---



\# FINAL SUMMARY



Learning-rate scheduling means changing the learning rate during training according to a rule.



A schedule may:



\- Reduce LR after a fixed number of epochs.

\- Gradually reduce LR.

\- Reduce LR when validation performance stops improving.

\- Increase LR during warm-up and reduce it later.



We choose the starting LR, schedule type, timing, and reduction amount by testing and observing training and validation behavior.



The optimizer still calculates gradients and updates weights. The scheduler changes the learning rate used by the optimizer.



The next useful practice is to calculate one complete step-decay example by hand, then run the same schedule in scratch Python and PyTorch and compare the learning-rate values.

