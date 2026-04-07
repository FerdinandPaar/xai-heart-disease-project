# Post-hoc Explanations for Heart Disease Classification

Ferdinand Paar | Radboud University, School of AI | April 2026

---

## Introduction

As machine learning models are deployed in clinical settings, a binary prediction of "high disease risk" is rarely enough on its own. Clinicians need to verify the model's reasoning before acting on it, and patients have a right to understand the basis for a medical recommendation. Post-hoc explanation methods address this by generating interpretable summaries after a prediction is made, without modifying the model itself (Arrieta et al., 2020).

Three methods are evaluated here: SHAP (Lundberg & Lee, 2017), LIME (Ribeiro et al., 2016), and counterfactual explanations (Wachter et al., 2017). SHAP and LIME are both widely used attribution methods, while counterfactuals represent a fundamentally different type of explanation - one that answers *what would need to change* rather than *why this outcome*. Together they cover the main categories of post-hoc explanation identified in the literature (Arrieta et al., 2020).

Heart disease prediction is well suited to this kind of analysis because the stakes are high, the input features have clear clinical meaning, and multiple stakeholders need different kinds of information from the same model.

**Research question:** How well can post-hoc explanation methods (SHAP, LIME, and counterfactual explanations) help us understand a black-box heart disease classifier, and which type of explanation is most useful for a non-expert end user?

---

## Methods

### Dataset and Model

The UCI Heart Disease dataset (Janosi et al., 1988) was used via the Kaggle mirror (1025 rows, 13 features, binary target). Because the dataset contains repeated patient profiles, a group-aware train/test split by profile signature was applied to prevent leakage. A Random Forest with 500 trees was trained; hold-out accuracy is 0.82, grouped 5-fold CV 0.81.

### SHAP

SHapley Additive exPlanations (Lundberg & Lee, 2017) assign each feature a contribution $\phi_i$ based on its average marginal effect across all possible feature subsets:

$$f(x) = E[f(X)] + \sum_{i=1}^{p} \phi_i$$

The method satisfies efficiency, symmetry, dummy, and additivity axioms, making it more theoretically grounded than heuristics like Gini importance. For tree models, `TreeExplainer` computes exact values in polynomial time with no sampling. This gives SHAP high fidelity and deterministic stability. Both local (waterfall) and global (beeswarm, bar, heatmap) views are available from the same computation.

### LIME

LIME (Ribeiro et al., 2016) builds a local linear surrogate by: (1) sampling perturbed versions of the instance, (2) weighting them by proximity using an exponential kernel, and (3) fitting a sparse linear model (LASSO) on the weighted samples. The coefficients are the feature importances for that patient. LIME reports an explicit local R² (fidelity) score per explanation. Stability is lower than SHAP because the sampling introduces variance; sparsity is tunable via the `num_features` parameter.

### Counterfactual Explanations

Counterfactuals (Wachter et al., 2017) answer a different question: given an instance with prediction $f(x) = y$, find $x'$ such that $f(x') \neq y$ and $\text{dist}(x, x')$ is minimised. This shifts the focus from attribution to recourse - showing the patient what could change. We use a nearest-opposite-neighbour method: from the test set, find the instance with the opposite predicted class and the smallest standardised Euclidean distance. Validity is guaranteed by construction. Plausibility is guaranteed because the counterfactual is a real patient record. Evaluation follows Wachter et al. (2017) and Mothilal et al. (2020): validity, proximity (L2 distance), sparsity (features changed), and plausibility.

---

## Results

### EDA and Model Performance

![Figure 1: EDA - Heart Disease Dataset](outputs/figure_01_eda_heart_disease_dataset.png)

Figure 1 shows the class distribution (499 vs. 526, near-balanced) and Pearson correlations. `cp` and `thalach` correlate most positively with disease (+0.43); `oldpeak` and `exang` most negatively (-0.43). `fbs` and `restecg` are near zero. The confusion matrix shows 79 correct no-disease, 90 correct disease, 25 false positives and 12 false negatives.

### SHAP Local and Global Results

![Figure 4: SHAP Waterfall - Instance 0](outputs/figure_04_shap_waterfall_instance0.png)

Figure 4 is the waterfall for instance 0. The base value E[f(X)] = 0.429; the final output f(x) = 0.378, so the model predicts no disease (correct). The three most important features are `ca=1` (–0.17, toward no disease), `oldpeak=0` (+0.10), and `chol=203` (+0.08).

![Figure 5: SHAP Beeswarm - Test Set](outputs/figure_05_shap_beeswarm_testset.png)

Figure 5 shows all test instances at once. `ca`: high values push toward no disease (fewer coloured vessels is a risk factor). `thal`: low values associate with higher disease risk. `oldpeak`: high values push toward disease, consistent with ST depression as a sign of reduced blood flow. `fbs` and `restecg` are pale throughout, confirming they contribute almost nothing. Computing SHAP for the full training set gives the same ranking: `ca` (mean |SHAP| = 0.10), `thal` (0.09), `oldpeak` (0.08), confirming stability.

Two contrastive instances (560 and 277, both f(x) = 0.966) were selected by Euclidean distance in SHAP space from instance 0 (f(x) = 0.004). Where instance 0 has `ca=–0.18` pulling toward no disease, both contrastive instances show `ca=+0.14` and `thal=+0.15` pushing toward disease. Every major bar changed sign, showing the RF applies different feature logic for different patients rather than a single fixed rule.

### LIME Results

![Figure 14: LIME - Instance 0](outputs/figure_14_lime_instance0.png)

Figure 14 is the LIME explanation for instance 0 (R² = 0.50, 8 features). Biggest bars opposing disease: `thal 2-3` (–0.18) and `ca 0-1` (–0.15). LIME represents features as binary conditions (e.g., `ca <= 1.00`) rather than continuous values, which is readable but loses precision compared to SHAP.

![Figure 16: LIME Fidelity vs Feature Count](outputs/figure_16_lime_fidelity_curve.png)

Figure 16 plots R² against feature count. R² is 0.16 with 1 feature, reaches 0.39 at 5, and flattens near 0.50 from 8 onward. A single feature cannot capture the RF's multi-dimensional local boundary. Most gain comes from the first 5 features; beyond 8, additional features add almost no fidelity but reduce readability.

### Counterfactual Results

![Figure 17: Counterfactual - Disease to No Disease](outputs/figure_17_counterfactual_bar.png)

Figure 17 shows the changes needed to flip a disease prediction to no disease. Seven features changed (L2 = 3.850, validity = True). Largest changes: `chol` (+27), `trestbps` (+10), `age` (–9). Three binary features also flipped. A second case (no disease to disease) is included in the notebook.

---

## Discussion

### Method Comparison and Pitfalls

SHAP provides the most complete picture: exact per-feature values, both locally (waterfall) and globally (beeswarm, bar, heatmap). LIME is faster for a single explanation but less stable across runs. A key advantage of LIME over SHAP is the explicit R² score, which signals when the local approximation is unreliable. Counterfactuals are the only actionable method, shifting the question from attribution to recourse.

All three methods agreed that `ca`, `thal`, `oldpeak`, and `cp` are the dominant features, providing cross-method validation that the model encodes genuine medical relationships.

Main pitfalls: SHAP assumes feature independence when computing marginal contributions; in practice several features are correlated. LIME's sampling variance is low with a fixed seed but repeating with a different seed can shift minor features. The nearest-neighbour counterfactual does not minimise sparsity - 7 changed features is harder to interpret than 2 or 3; DiCE (Mothilal et al., 2020) explicitly optimises this. Features like `age` and `sex` are immutable in practice but can appear in counterfactuals, a limitation discussed by Ustun et al. (2019).

### Human-Centered Considerations

Three aspects from Liao et al. (2021) apply directly to this use case.

Different stakeholders need different explanation types. A data scientist benefits from the global SHAP bar chart; a cardiologist wants the local waterfall to check specific features against clinical knowledge; a patient asking "how do I lower my risk?" needs a plain-language counterfactual. Cai et al. (2019) found the same with radiologists: explanations need to fit into the clinical workflow, not appear as an afterthought.

Cognitive load limits utility. Figure 16 shows that going from 8 to 13 LIME features gains almost no fidelity. Miller (2019) reviewed evidence that effective explanations are short, contrastive and adapted to the audience - which supports a 5-feature default for patient-facing tools and more for researchers.

A convincing explanation can cause over-trust. A clean LIME bar chart might lead a clinician to accept a wrong prediction. Showing the RF probability and R² together throughout the notebook provides at least a partial reliability signal; a low R² means the surrogate is a poor local fit.

---

## Conclusion

SHAP gave the most complete picture with exact values for both local and global analysis. LIME provided fast local summaries with a built-in fidelity metric but some sampling instability. Counterfactuals are the only method that answers "what to change", making them most relevant for patient-facing contexts and GDPR Article 22 recourse requirements.

`ca`, `thal`, `oldpeak`, and `cp` appeared as dominant features across all three methods. No single method is sufficient for all stakeholders; a complete clinical XAI system should combine them.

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
