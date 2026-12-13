<sub> _PLEASE NOTE: SLAMMO IS CURRENTLY IN DEVELOPMENT AND THINGS WITHIN THIS FILE ARE SUBJECT TO CHANGE._ </sub>

---
Slammo is not _just_ an "N-Gram".

Slammo is an SLM built with my own architecture using Zero Neural Networks;
Instead, Slammo relies on a stack of contexters, N-Grams, a tokenizer, and more.

This means Slammo is capable of generalization and unforeseen generation.
---

# *CHAT:* 
To talk to Slammo, please navigate to ```src/``` and run ```Slammo.py```, that's it, that is all you do.
_(a chat should appear and Slammo will generate an introduction message, when it is your turn to input a 'YOU >' prompt will appear.)_

# *TRAINING:*
To re-train Slammo:
 1. Navigate to ```rsrc/TrainingData/``` and place your training data text file in there, (You _may_ delete ```NoData.txt``` if you so wish, as long as another takes its place.)
 2. Navigate to ```rsrc/Weights/``` and delete, or rename ```CerebralBrain.PNG```,
 3. Navigate to ```src/Slammo.py```, open it for editing and locate the ```'DATASET_PATH'``` declaration, change ```NoData.txt``` to the name of your training data file.
---


<sub> _© Ann 2026._ </sub> ![Trans Pride](https://img.shields.io/badge/pride-trans-5BCEFA?logo=heart&logoColor=F5A9B8)


---
