# Explainable AI Report - Post-hoc Explanations on Heart Disease Classification

Ferdinand Paar | Radboud University, School of AI | April 2026

---

## Introduction

This report answers the questions from workgroup 4. Part A covers LIME explanations for a regression and an image task. Part B covers SHAP plus counterfactual explanations for the heart disease dataset and reflects on the human-centered XAI paper by Liao et al. (2021).

---

## Part A - LIME

### Regression task

The local surrogate model in LIME is a **sparse linear regression** (LASSO). Its coefficients are the feature importances for that specific prediction.

When factors have opposing directions it means the model is balancing competing signals at the same time. In the insurance task, "smoker=yes" pushes the prediction toward high cost while "age=25" pushes it lower - the final value is just the net balance of all these individual contributions.

Using 1 feature drops fidelity a lot because the RF uses all features together to make a decision, and a single linear term can only capture one slice of that. R² is correspondingly low. Adding features helps fast: R² goes from 0.16 with 1 feature to around 0.39 at 5 features, then levels off near 0.50 (see Figure 16 in the heart disease results). Most of the gain comes from the first 5 features.

### Image classification task

LIME for images splits the image into superpixels (groups of pixels with similar color/texture) and randomly masks some of them out to see which ones matter for the prediction. Positive superpixels support the predicted label, negative ones push against it.

For the cat-and-dog image the top-5 labels and probabilities are in the notebook. Fewer superpixels produce a coarser explanation that can miss local detail; more give finer resolution but become noisier. A mid-range count works best.

---

## Part B - SHAP

### Dataset and Model

![Figure 1: EDA - Heart Disease Dataset](outputs/figure_01_eda_heart_disease_dataset.png)

Figure 1 shows the class distribution and Pearson correlations with the target. The classes are nearly balanced (499 vs. 526). `cp` and `thalach` have the strongest positive correlations (around +0.43), while `oldpeak` and `exang` have the strongest negative ones (around -0.43). `fbs` and `restecg` are close to zero and contribute very little to the predictions.

The model is a Random Forest with 500 trees. A grouped train/test split was used to prevent leakage from duplicated patient profiles. Hold-out accuracy is 0.82, grouped 5-fold CV 0.81. On the test set: 79 correct no-disease, 90 correct disease, 25 false positives and 12 false negatives.

### Q1 and Q2

![Figure 4: SHAP Waterfall - Instance 0](outputs/figure_04_shap_waterfall_instance0.png)

Figure 4 is the SHAP waterfall plot for instance 0. The base value E[f(X)] = 0.429 is the model's average predicted probability across the training data. The final output f(x) = 0.378 is below this, so the model predicts no disease. The true label is also no disease, so the prediction is correct.

The 3 most important features for this instance are `ca=1` (-0.17), `oldpeak=0` (+0.10) and `chol=203` (+0.08). `ca` has the biggest effect, pulling toward no disease. Both are the correct top-3 regardless of patient since they consistently show large bars in the global plots too.

### Q3

![Figure 5: SHAP Beeswarm - Test Set](outputs/figure_05_shap_beeswarm_testset.png)

Figure 5 places all test instances on one plot. Each dot is one patient, horizontal position is their SHAP value for that feature, and color shows the original feature value (red = high, blue = low). Three features worth describing:

`ca`: High values (red, many coloured vessels) push toward no disease; low values toward disease. So fewer coloured vessels is a risk factor.

`thal`: Low values (blue) push toward disease, matching certain thalassemia types being associated with higher risk.

`oldpeak`: High values (red) push toward disease, consistent with the EDA result in Figure 1 - ST depression during exercise signals reduced blood flow.

### Q4

Sorting instances by predicted output in the heatmap shows a clear gradient from a blue left (low risk) to a red right (high risk) for `ca`, `thal` and `oldpeak`. Features like `fbs`, `restecg` and `age` are pale across the full range - the model ignores them regardless of the prediction.

### Q5 and Q6

Computing SHAP for the full training set gives the same ranking: `ca` (mean |SHAP| = 0.10), `thal` (0.09), `oldpeak` (0.08). The plots are denser with 820 instances instead of 205 and bar values are slightly smoother, but no new pattern comes out.

### Q7 and Q8

Two contrastive instances (560 and 277, both f(x) = 0.966) were found by Euclidean distance in SHAP space from instance 0 (f(x) = 0.004). Where instance 0 has `ca=-0.18` and `thal=-0.14` pulling toward no disease, both contrastive instances have `thal=+0.15` and `ca=+0.14` pushing toward disease, with `trestbps=+0.12` and `chol=+0.12` on top. Every major bar changed sign - the RF uses different logic for different patients. Waterfall plots for all three are in the notebook (Figures 11-13).

---

### LIME on Heart Disease

![Figure 14: LIME - Instance 0 (No Disease)](outputs/figure_14_lime_instance0.png)

Figure 14 is the LIME explanation for instance 0 (R² = 0.500, 8 features). Biggest bars opposing disease: `thal 2-3` (-0.18) and `ca 0-1` (-0.15). Biggest bars supporting disease: `slope 1-2` (+0.10) and `oldpeak = 0` (+0.10). LIME uses bin conditions (e.g. `ca <= 1.00`) instead of continuous values - reads like a rule but loses exact magnitudes. A disease instance (Figure 15 in the notebook) shows the reverse pattern, with `ca <= 0.00` (+0.23) and `thal <= 2.00` (+0.19) now dominant.

![Figure 16: LIME Fidelity vs Feature Count](outputs/figure_16_lime_fidelity_curve.png)

Figure 16 plots local R² against feature count for instance 0. R² starts at 0.16 with 1 feature, reaches 0.39 at 5, and flattens near 0.50 from 8 onward. Adding more than 5 features barely improves fidelity but makes the chart harder to read. The default of 8 features captures essentially all available local fidelity at a still-readable length.

---

### Counterfactual Explanations (new method)

![Figure 17: Counterfactual - Disease to No Disease](outputs/figure_17_counterfactual_bar.png)

Figure 17 shows the changes needed to flip a disease prediction to no disease using nearest-opposite-neighbour. Seven features changed (L2 = 3.850, validity = True). The biggest changes are `chol` (+27, from 248 to 275), `trestbps` (+10), and `age` (-9). Three binary features also flipped: `sex`, `exang` and `ca`.

Validity is guaranteed because the counterfactual is drawn from the opposite predicted class. Plausibility is guaranteed because it is a real patient record. The main limitation is that sparsity is not optimised - 7 changed features is harder to interpret than a 2 or 3 feature counterfactual. Methods like DiCE (Mothilal et al., 2020) explicitly minimise the number of changes. Also `age` and `sex` cannot be changed in practice, so a real clinical application would need to restrict the search to actionable features only (Ustun et al., 2019).

---

## Human-Centered XAI - Liao et al. (2021)

Three aspects from this paper stood out.

**Different people need different types of explanations.** A data scientist needs a global bar chart; a doctor wants a local waterfall to check a specific case against clinical judgment; a patient asking "how do I lower my risk?" needs a plain-language counterfactual. There is no best format in general - it depends on who is asking. Cai et al. (2019) confirmed this with radiologists: clinicians needed explanations that fit into their workflow, not just output shown after the fact.

**Cognitive load limits how much is useful.** Showing all 13 features can make things harder, not easier, for a non-expert. Going from 8 to 13 features in LIME gains almost no fidelity (Figure 16) but makes the output harder to act on. Miller (2019) found in a review of social science research that good explanations are short, contrastive and adapted to the audience.

**A convincing explanation can cause over-trust.** A clean LIME chart might lead a clinician to accept a prediction without questioning it, which is most dangerous when the model gives a false negative. The RF probability and LIME R² are shown together in the notebook to give a partial signal about reliability - a low R² means the surrogate is a poor local fit and the explanation should be read with caution.

---

## Conclusion

SHAP gave the most complete view with exact values for both local and global analysis. LIME gave fast local summaries with a fidelity score but some instability. Counterfactuals are the only method that answers "what to change", most useful for patients and regulatory contexts, though sparsity and actionability need improvement.

`ca`, `thal`, `oldpeak` and `cp` came out as the most important features across all three methods. No single method is enough on its own.

---

## References

Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). Why should I trust you? Explaining the predictions of any classifier. KDD.

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.

Wachter, S., Mittelstadt, B., & Russell, C. (2017). Counterfactual explanations without opening the black box. Harvard JOLT.

Mothilal, R. K., Sharma, A., & Tan, C. (2020). Explaining machine learning classifiers through diverse counterfactual explanations. ACM FAccT.

Liao, Q. V., Gruen, D., & Miller, S. (2021). Questioning the AI: Informing design practices for XAI user experiences. CHI.

Cai, C. J., et al. (2019). Human-centered tools for coping with imperfect algorithms during medical decision-making. CHI.

Miller, T. (2019). Explanation in artificial intelligence: Insights from the social sciences. Artificial Intelligence, 267, 1-38.

Arrieta, A. B., et al. (2020). Explainable artificial intelligence (XAI): Concepts, taxonomies, opportunities and challenges toward responsible AI. Information Fusion, 58, 82-115.

Ustun, B., Spangher, A., & Liu, Y. (2019). Actionable recourse in linear classification. ACM FAccT.

Code: https://github.com/FerdinandPaar/xai-heart-disease-project
