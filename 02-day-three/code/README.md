# Code

One folder per dataset, in the order the rounds were run. Each has the protocol frozen before the builds, the data split, the scoring script, the models broken on purpose and the report card. `deviations.md` lists what went differently.

- `support2/`: seriously ill adults, 54 builds
- `diabetes/`: 30-day readmissions, 15 builds
- `invented-hospital/`: 45 builds. `prep.py 90417 OUTPUT_FOLDER` makes the exact file used in the study.
- `requests.json`: the three requests, word for word

The scripts are the ones used in the study, with the folder names changed to `/study/...`. Set those paths to your own before running. Python 3 with pandas, numpy, scikit-learn and lightgbm.
