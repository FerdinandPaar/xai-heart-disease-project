# XAI Explainable AI project

this repo has my bachelor xai assignment work. the final report idea is mostly around heart disease prediction and then explaining a random forest model with LIME, SHAP, and a simple counterfactual example.

## what is in here

- `X_AI_Ass4/final_report_draft.md` - rough report draft
- `X_AI_Ass4/pitch_outline.md` - short pitch structure
- `X_AI_Ass4/heart_xai_code.py` - script that trains the model and saves some explanation outputs

## how to run

1. make sure you are in the repo root
2. install the packages
3. run the script

```bash
python3 -m pip install -r requirements.txt
python3 X_AI_Ass4/heart_xai_code.py
```

## what the script does

- loads the heart dataset
- trains a random forest classifier
- prints test accuracy
- saves SHAP bar, beeswarm, and waterfall plots
- saves one LIME html explanation
- saves a simple nearest-opposite-example counterfactual csv

outputs are written to `X_AI_Ass4/outputs`.

## paper note

for the final report i looked up some highly cited papers too. the main ones i use are LIME, SHAP, Wachter counterfactuals, Mothilal/DiCE, and the Arrieta XAI survey.
