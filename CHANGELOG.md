# Changelog:

#### _15/12/2026_ (v1.0.0 - v1.0.4)

> - Removed pickle entirely, reducing imports - while improving overall security.
> - Reason being because the prior method used `Pickle` which would treat data within the `CerebralBrain.PNG` as executable, 
meaning it had a huge Remote Code Execution risk if using 3rd party weights.

---

1. Replaced insecure Pickle method related to file loading, writing, and reading with a safer method avoiding RCE this time.

2. Organised new method into 2 new sub functions (containing the new methods) within the ```BrainGeneration``` class.

3. Old weights converted to new format.

4. Updated the header message that appears at the start of the chat to mention the disclaimer.

---


#### _16/12/2026_ (v1.0.5 - v1.1.0)

> - Made some quality of life improvements and bug fixes.
> - Reason being because I wanted to, and the bug was bad.


1. Added an "Any key" message after the exiting message to ensure the window doesn't close instantly before the user can read the message for the release build.

2. Fixed issue where punctuation wasn't stripped for some checks.

3. Changed code order a bit to accommodate for punctuation stripping.

4. Fixed the auto-install stub to ensure it tries to install 'pillow' instead of 'PIL' in the pip command itself.

5. Made the text in the TUI colourful with Red, Yellow, Green, and Cyanish.

6. Removed "are" from WordExclusions for now.

> #### Minor _corrections_ and not included in numbering:
> - Corrected "Release" to "Pre-release" in the file's header,
> - Applied coloured text to most places where it was missing.
> - Added a single line using the os module in order to fix colour rendering in the terminal.
---

#### _17/12/2026_ (v1.1.0 - v1.1.3)
// TO FILL IN. //
---

#### _18/12/2026_ (v1.1.0 - v1.1.5)
> - Made User Interface Adjustments and Improvements.
> - Reason being because I wanted the interface to be clearer and "prettier", and wanted Slammo to be able to use a TTS voice if needed, and the tokenizer was annoying me.

1. Added TTS, 
2. Added TTS toggle command,  
3. Added tracking/print statement indicator thingy. 
4. Updated chat banner thing, updated tokenizer to handle ascii faces and quotes better.

---


#### _21/12/2026_ (v1.1.5 - v1.1.9)
> - Further improved User Interface, added massive new update to training.
> - Reason being to improve the user experience, and make way for future updates to training like proper 'pre-training', and additionally just trying to teach Slammo how to use tokens directly from the user's input.


1. Added a 'DSL' Data-format for "pre"-training that allows me to teach Slammo how to use data from the user's input in Slammo's response.
2. Added 3 datasets under the 'DSL' format.
3. Improved some UI/TUI features.
4. Added some comments and updated others.

---
