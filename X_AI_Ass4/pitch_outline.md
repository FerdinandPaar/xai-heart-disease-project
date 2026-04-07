# Pitch outline

## 1. what is the project

I made a heart disease prediction model and then tried to explain it with post-hoc XAI methods.

## 2. why this use case

Heart disease is a serious domain, so it is not enough to just say yes or no. i wanted to see if explanations can help make the prediction more understandable.

## 3. what i used

- random forest classifier on heart.csv
- LIME for local explanations
- SHAP for local and global explanations
- counterfactual explanations as the new method that was not covered in the lecture

## 4. main result

The same few features keep showing up: cp, thalach, oldpeak, and ca. SHAP gave the clearest overview, LIME gave a quick single-case explanation, and counterfactuals showed what would need to change for the prediction to flip.

## 5. problem / limitation

The explanations are useful, but they can still be unstable or unrealistic. in medical data especially, a counterfactual can suggest changes that are not really possible for a patient.

## 6. ending sentence

So the main takeaway is that explanations help, but they should be used carefully and not treated like perfect truth.
