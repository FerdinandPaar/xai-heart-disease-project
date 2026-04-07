# XAI — Heart Disease Prediction

Bachelor assignment on explainable AI. A Random Forest classifier is trained on the Cleveland Heart Disease dataset and explained using SHAP, LIME, and counterfactual examples.

## Files

- `X_AI_Ass4/heart_xai_notebook.ipynb` — main notebook (training, evaluation, all explanations)
- `X_AI_Ass4/final_report_draft.md` — written report
- `heart.csv` — dataset (Cleveland Heart Disease, UCI)
- `requirements.txt` — dependencies

## Running the notebook

```bash
python3 -m pip install -r requirements.txt
jupyter lab X_AI_Ass4/heart_xai_notebook.ipynb
```

Outputs (figures, CSVs) are saved to `X_AI_Ass4/outputs/`.
