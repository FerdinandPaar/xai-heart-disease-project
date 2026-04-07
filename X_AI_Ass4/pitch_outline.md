# Pitch outline

## 1. what is the project

I trained a random forest classifier on a heart disease dataset and applied three post-hoc XAI methods to explain its predictions: SHAP, LIME, and counterfactual explanations.

## 2. why this use case

Heart disease prediction is high stakes. A binary yes or no answer is not enough for a doctor or a patient. The explanation needs to show why the model said what it said, so a human can decide whether to trust it.

## 3. what i used

- dataset: UCI Heart Disease from Kaggle, 1025 rows with about 302 unique patient profiles
- model: random forest classifier, 500 trees
- evaluation: grouped train/test split to avoid leakage from repeated profiles, hold-out accuracy 0.82, grouped 5-fold CV around 0.81
- SHAP: TreeExplainer, local waterfall plots and global beeswarm, heatmap, and bar charts
- LIME: local surrogate model with fidelity (R2) score, tested with different feature counts
- counterfactuals: nearest-opposite-neighbour method, the new method not in the lectures

## 4. main result

The same four features keep showing up across all three methods: cp (chest pain type), thalach (max heart rate), oldpeak (ST depression), and ca (number of vessels). SHAP gave the clearest global picture. LIME gave a quick local explanation with a concrete fidelity score. Counterfactuals showed exactly which feature values would need to change to flip the prediction.

## 5. problem / limitation

The explanations are useful but not perfect. LIME is less stable because it uses random sampling. Counterfactuals can suggest changes to features like age or sex that a patient cannot actually change. The dataset also has many repeated rows, so evaluation needs a grouped split to avoid inflated accuracy.

## 6. ending sentence

The main takeaway is that no single method is enough on its own. SHAP, LIME, and counterfactuals each answer a different question, and a real XAI system should use all three depending on who is asking.
