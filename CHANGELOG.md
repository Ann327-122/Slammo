# Changelog:

#### _15/12/2026_

> - Removed pickle entirely, reducing imports - while improving overall security.
> - Reason being because the prior method used `Pickle` which would treat data within the `CerebralBrain.PNG` as executable, 
meaning it had a huge Remote Code Execution risk if using 3rd party weights.

---

1. Replaced insecure Pickle method related to file loading, writing, and reading with a safer method avoiding RCE this time.

2. Organised new method into 2 new sub functions (containing the new methods) within the ```BrainGeneration``` class.

3. Old weights converted to new format.

4. Updated the header message that appears at the start of the chat to mention the disclaimer.

---


