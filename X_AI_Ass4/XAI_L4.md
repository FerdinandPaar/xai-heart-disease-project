### Metadata
- **Author**: Ferdinand Paar
- **Daily Note Link / Date**: [[2026-03-05]]
- **Tags**: #
- **Related**: [[XAI Explainable ai]], [[]]
## Overview

# Explainable AI: Post-hoc Explanations
*19th February 2026*
Marcos L. P. Bueno
School of AI – Radboud University & Donders Institute

---

## Lecture Overview

•⁠  ⁠*Previous lectures: interpretable-by-design models*
  - Bayesian network (MPE, etc)
  - Linear & logistic models (feature importance)
  - Tree models
•⁠  ⁠*Today: post-hoc explanations*
  - Useful in situations where the ML model is complex (e.g. a deep neural net)
  - The post-hoc explanation is built on top of a (possibly complex) model
  - The explanation is usually human-friendly
  - We will focus on post-hoc explanations that are *model-agnostic*
    - Can explain any model
    - We assume we only have access to inputs and outputs of the ML model to be explained.

---

## LIME

•⁠  ⁠*Local **Interpretable **Model-agnostic **E*xplanation (Ribeiro et al. 2016)
  - *Local*: explains a single instance
  - *Interpretable*: the explanation is human-friendly
  - *Model-agnostic: can explain *any model
  - *Explanation*: describes the logic from inputs to a prediction

•⁠  ⁠LIME can explain models based on tabular data, text, images, etc.

Ribeiro et al. (2016) — > 30k citations so far!

[Reference: "Why Should I Trust You?" Explaining the Predictions of Any Classifier — Ribeiro, Singh, Guestrin (University of Washington)]

---

## LIME for Tabular Data Classification

[Diagram: Mushroom Characteristics (Odor, size, etc.) → ML Model → Poisonous → Why? → LIME Explanations → Because]

Example output — bar chart showing feature contributions:
•⁠  ⁠[orange bars, pushing toward "poisonous"]: odor=foul (0.26), stalk-surface-abo... (0.11), spore-print-color=... (0.08), stalk-surface-bel... (0.06)
•⁠  ⁠[blue bar, pushing toward "edible"]: gill-size=broad (0.13)

Source: https://www.youtube.com/watch?v=vz_fkVkoGFM

---

## LIME for Image Classification

[Diagram: Image of dog and cat → ML Model → "Labrador Retriever" → Why? → LIME Explanations → Because → greyed-out image showing only the dog region highlighted]

The explanation highlights which image regions (superpixels) were responsible for the classification as Labrador Retriever.

Source: https://www.youtube.com/watch?v=vz_fkVkoGFM

---

## LIME: How It Works

*Intuition of the method:*
•⁠  ⁠The decision boundary might be very complex *globally* (see example).
•⁠  ⁠However, on a *local scale* the decision boundary is simpler (imagine you had a 'microscope' to traverse the region)

•⁠  ⁠This is useful for explaining a *specific instance*

[Diagram: Two panels — left labeled "Global / Complex Non-linear" showing an irregular decision boundary with + and • points; right labeled "Local / Simple Linear" showing a zoomed-in linear boundary around the instance of interest (bright red cross)]

Ribeiro et al. (2016)

---

## LIME: How It Works (Algorithm)

How to generate an explanation for an instance X?
[red/italic: (bright red)]

•⁠  ⁠Sample instances in the vicinity of X
•⁠  ⁠Apply a distance weighting to the sampled instances // use a kernel function
•⁠  ⁠Train a (sparse) linear model on the sampled instances

•⁠  ⁠The explanation of X is the trained *linear local model*
  - The coefficients will indicate the *feature importance for X*
  - Also called *surrogate model*
  - *Local explanation*

•⁠  ⁠Usually, we consider a sparse linear model like LASSO (to enforce feature selection - interpretability)

Ribeiro et al. (2016)

---

## LIME: Explaining Images

[Diagram showing the LIME process for image classification of a tree frog:]

Original Image → P(tree frog) = 0.54

Perturbed Instances (superpixels masked/unmasked) with corresponding predictions:
| Perturbed Instance | P(tree frog) |
|---|---|
| [frog body + background visible, head region masked] | 0.85 |
| [only small fragments visible] | 0.00001 |
| [most of frog visible] | 0.52 |

→ Locally weighted regression (plot of query point and nearby samples) → Explanation (image showing only the frog body region highlighted, rest greyed out)

Source: https://www.oreilly.com/content/introduction-to-local-interpretable-model-agnostic-explanations-lime/

---

## Example: Adult Census Dataset

•⁠  ⁠Predict whether the annual income of an individual exceeds $50K/yr based on census data.
•⁠  ⁠Trained an XGBoost classifier
•⁠  ⁠Accuracy ~ 87%
•⁠  ⁠Let's explain some predictions

*Variables Table:*

| Variable Name | Role | Type | Demographic | Description | Units | Missing Values |
|---|---|---|---|---|---|---|
| age | Feature | Integer | Age | N/A | | no |
| workclass | Feature | Categorical | Income | Private, Self-emp-not-inc, Self-emp-inc, Federal-gov, Local-gov, State-gov, Without-pay, Never-worked. | | yes |
| fnlwgt | Feature | Integer | | | | no |
| education | Feature | Categorical | Education Level | Bachelors, Some-college, 11th, HS-grad, Prof-school, Assoc-acdm, Assoc-voc, 9th, 7th-8th, 12th, Masters, 1st-4th, 10th, Doctorate, 5th-6th, Preschool. | | no |
| education-num | Feature | Integer | Education Level | | | no |
| marital-status | Feature | Categorical | Other | Married-civ-spouse, Divorced, Never-married, Separated, Widowed, Married-spouse-absent, Married-AF-spouse. | | no |

See all features: https://archive.ics.uci.edu/dataset/2/adult
Full notebook: https://marcotcr.github.io/lime/tutorials/Tutorial%20-%20continuous%20and%20categorical%20features.html

---

## Example: Instance 1

*Prediction probabilities:*
•⁠  ⁠<=50K: 0.00
•⁠  ⁠>50K: 1.00 [full orange bar]

*LIME Explanation (lasso with 5 feat.):*

[orange bars, all pushing toward >50K]:
•⁠  ⁠Capital Gain > 0.00 → 0.46
•⁠  ⁠Marital Status=Marri... → 0.18
•⁠  ⁠Education-Num > ... → 0.12
•⁠  ⁠Hours per week > ... → 0.09
•⁠  ⁠Age > 48.00 → 0.07

*Instance feature values:*

| Feature | Value |
|---|---|
| Capital Gain | 15024.00 |
| Marital Status=Married-civ-spouse | True |
| Education-Num | 15.00 |
| Hours per week | 60.00 |
| Age | 51.00 |

---

## Example: Instance 2

*Prediction probabilities:*
•⁠  ⁠<=50K: 1.00 [full blue bar]
•⁠  ⁠>50K: 0.00

*LIME Explanation (lasso with 5 feat.):*

[blue bars, all pushing toward <=50K]:
•⁠  ⁠Capital Gain <= 0.00 → 0.49
•⁠  ⁠Age <= 28.00 → 0.12
•⁠  ⁠Marital Status=Neve... → 0.11
•⁠  ⁠Hours per week <= ... → 0.09
•⁠  ⁠Education-Num <=... → 0.09

*Instance feature values:*

| Feature | Value |
|---|---|
| Capital Gain | 0.00 |
| Age | 19.00 |
| Marital Status=Never-married | True |
| Hours per week | 30.00 |
| Education-Num | 9.00 |

---

## Pros and Cons

*Advantages*

•⁠  ⁠You can choose the type of local model to use (linear, tree, etc)
•⁠  ⁠*Fidelity measure*: we know how well the local model approximates the black box predictions -> indicates reliability of the explanation

Molnar (2020)

---

## Pros and Cons (continued)

*Disadvantages*

•⁠  ⁠Parameters of LIME to be tuned; not easy, results can be affected:
  - Control of similarity in sampling
  - kernel function (distance between two points)
•⁠  ⁠Instability, e.g. repeating the sampling can lead to different explanations

Molnar (2020)

---

## Reading List (LIME)

•⁠  ⁠(LIME) Ribeiro, M. T., Singh, S., & Guestrin, C. (2016, August). "Why should I trust you?" Explaining the predictions of any classifier. In Proceedings of the 22nd ACM SIGKDD international conference on knowledge discovery and data mining (pp. 1135-1144).
•⁠  ⁠Molnar, C. Chapt 9.2
•⁠  ⁠Arrieta, A. B., Díaz-Rodríguez, N., Del Ser, J., Bennetot, A., Tabik, S., Barbado, A., ... & Herrera, F. (2020). Explainable Artificial Intelligence (XAI): Concepts, taxonomies, opportunities and challenges toward responsible AI. Information fusion, 58, 82-115.

---

## Shapley Values & SHAP

[Section title slide]

---

## Shapley Values

•⁠  ⁠*Shapley values*: method from game theory that tells us how to fairly distribute "payout" to players depending on their contribution to the total payout
•⁠  ⁠*Players, games, payout in ML context*
  - It provides *local explanations* (explains an individual instance)
  - *Model-agnostic method* (can explain any ML model)

---

## Shapley Values: Example

•⁠  ⁠Task: predict the price of an apartment (the "*game*")
•⁠  ⁠What's the contribution of each "player" to the "payout"?
  - *Player = feature*
  - *Payout = prediction value*

•⁠  ⁠E.g. instance ⁠ park-nearby, size-50m, floor-2, cat-banned ⁠
•⁠  ⁠prediction = 300,000; average prediction = 310,000; difference = -10,000;
  what does explain this difference?

•⁠  ⁠Need to compute the contribution of each *feature value*
•⁠  ⁠E.g. cat-banned?
•⁠  ⁠Intuition: compute the prediction using cat-banned minus prediction with random(cat) in all possible "ways", then take the average

[Diagram: park (tree icon, checkmark), building (50m², 2nd Floor), cat (X mark) → €300,000]

Molnar (2022)

---

## Contribution of cat-banned?

Instance: ⁠ park-nearby, size-50m, floor-2, cat-banned ⁠

•⁠  ⁠Coalition: situation where a subset of features of the instance are "locked"
•⁠  ⁠E.g. Coalition: [blue: park-nearby & size-50m]
•⁠  ⁠What's the *contribution* of cat-banned in this coalition?
  - Randomly select an instance from the data.
  - Get the values of the absent players ([red: floor]), except cat (which is set to cat-banned); obtain prediction 1
  - Get the values of all absent players ([red: floor + cat]); obtain prediction 2
  - Difference between predictions is the *contribution* (10k, see figure)

•⁠  ⁠We can obtain a better estimate of the contribution by repeating this sampling step

[Diagram:
•⁠  ⁠Row 1: park (✓), building 50m² 1st Floor, cat (✗) → €310,000
•⁠  ⁠Row 2: park (✓), building 50m² 1st Floor, cat (✓) → €320,000
•⁠  ⁠Difference = contribution of cat-banned = -10,000 (i.e., cat-banned reduces price by 10k)]

Molnar (2022)

---

## Contribution of cat-banned in All Coalitions

Instance: ⁠ park-nearby, size-50m, floor-2, cat-banned ⁠

•⁠  ⁠If we compute the difference in predictions for *all possible coalitions* (see figure), we get the Shapley value for cat-banned.
•⁠  ⁠*Shapley value*: average marginal contribution of a feature value across all possible coalitions.

[Diagram showing all possible coalitions for 3 features (park, size/floor, cat):
•⁠  ⁠Coalition {}: [empty set symbol] | 50m² | 2nd Floor
•⁠  ⁠Coalition {park}: park(✓) | 50m² 2nd Floor | [separate: 50m² 2nd Floor]
•⁠  ⁠Coalition {park, size/floor}: park(✓) | 50m² 2nd Floor
Coalitions are combined with/without cat-banned to compute marginal contributions]

Molnar (2022)

---

## Shapley Value

•⁠  ⁠*How to interpret*
  - Given the current set of feature values, the contribution of a feature value to the difference between the actual prediction and the mean prediction is the estimated Shapley value

•⁠  ⁠*How NOT to interpret*
  - The Shapley value is the difference of the predicted value after removing the feature from the model training

Bent/Coursera (2024)

---

## SHAP

•⁠  ⁠*SHapley **Additive exP*lanations
•⁠  ⁠Computing exact Shapley values is very time consuming (exponential)
•⁠  ⁠SHAP proposes a way to approximate Shapley values

---

## SHAP Kernel

•⁠  ⁠Samples coalitions and fits a linear regression model, where:
  - The variables are whether a feature is *present or absent* in the coalition
  - The output value is the prediction
•⁠  ⁠Coefficients of the fitted linear regression model are the *approximations of Shapley values*

---

## SHAP Kernel Process

 1.⁠ ⁠Sample coalitions ⁠ z_k' ∈ {0,1}^M ⁠, ⁠ k ∈ {1…K} ⁠; (1=feature present in coalition, 0 = feature absent); M = max. nb of features
 2.⁠ ⁠Get prediction for each ⁠ z_k' ⁠
 3.⁠ ⁠Compute the weight for each ⁠ z_k' ⁠ using the SHAP kernel
 4.⁠ ⁠Fit weighted linear model
 5.⁠ ⁠Return Shapley values ⁠ φ_k ⁠, the coefficients from the linear model

[Diagram showing the mapping from coalitions to feature values:
•⁠  ⁠Instance x: ⁠ x' = [Age: 1 | Weight: 1 | Color: 1] ⁠ → ⁠ x = [Age: 0.5 | Weight: 20 | Color: Blue] ⁠
•⁠  ⁠Instance with 'absent' features: ⁠ z' = [Age: 1 | Weight: 0 | Color: 0] ⁠ → ⁠ z = [Age: 0.5 | Weight: 20→17(red) | Color: Blue→Pink(red)] ⁠
  - Absent features replaced with values from a randomly sampled data instance]

Molnar (2022)

---

## Example: Risk Factors for Cervical Cancer (Classification)

•⁠  ⁠Indicators and risk factors for predicting whether a woman will get cervical cancer, based on demographic data, lifestyle, and medical history ([link]), such as:
  - Age in years
  - Number of sexual partners
  - First sexual intercourse (age in years)
  - Number of pregnancies
  - Smoking yes or no
  - Smoking (in years)
  - Hormonal contraceptives yes or no
  - Hormonal contraceptives (in years)
  - Intrauterine device yes or no (IUD)
  - Number of years with an intrauterine device (IUD)

*Average prediction = 0.066*

[Force plot 1 — instance near average (prediction = 0.066):]
•⁠  ⁠[red/pink arrows pushing right, risk increasing]: STDs = 1.0, IUD.years = 6.0, STDs.number = 2.0
•⁠  ⁠[blue arrows pushing left, risk decreasing]: Hormonal.Contraceptives.years = 7.0, Age = 42.0

[Force plot 2 — high-risk instance (prediction = 0.71):]
•⁠  ⁠[red/pink arrows, large, risk increasing]: First.sexual.intercourse = 17.0, Num.of.pregnancies = 6.0, IUD = 1.0, IUD.years = 7.0, Age = 51.0, Smokes.years = 34.0

Molnar (2022)

---

## SHAP Feature Importance

•⁠  ⁠To get the global importance of a feature, we average the absolute Shapley values across the data
•⁠  ⁠*Global explanation*
•⁠  ⁠Example: Random forest trained on the cervical cancer dataset

[Bar chart — horizontal bars sorted by mean |SHAP value| (average impact on model output magnitude), x-axis range 0.000 to 0.020+:]

Features ranked by importance (approximate, descending):
 1.⁠ ⁠Hormonal.Contraceptives..years. [longest bar, ~0.022]
 2.⁠ ⁠Age
 3.⁠ ⁠First.sexual.intercourse
 4.⁠ ⁠Num.of.pregnancies
 5.⁠ ⁠Number.of.sexual.partners
 6.⁠ ⁠Hormonal.Contraceptives
 7.⁠ ⁠STDs..number.
 8.⁠ ⁠IUD..years.
 9.⁠ ⁠STDs
10.⁠ ⁠Smokes..years.
11.⁠ ⁠STDs..Number.of.diagnosis
12.⁠ ⁠IUD
13.⁠ ⁠Smokes
14.⁠ ⁠STDs..Time.since.first.diagnosis
15.⁠ ⁠STDs..Time.since.last.diagnosis [shortest bar]

Caption: "SHAP feature importance measured as the mean absolute Shapley values. The number of years with hormonal contraceptives was the most important feature, changing the predicted absolute cancer probability on average by 2.4 percentage points (0.024 on x-axis)."

Molnar (2022)

---

## SHAP Summary Plot

•⁠  ⁠Visualization of individual feature effects in a "global" way
•⁠  ⁠For a given feature, plot its Shapley values across the data, together with the feature values

[Beeswarm/dot plot — x-axis: SHAP value (impact on model output) from -0.1 to 0.3; y-axis: features (same order as feature importance plot); color scale: blue=Low feature value, pink/red=High feature value]

Key observations from the plot:
•⁠  ⁠Hormonal.Contraceptives..years.: high values (pink/red dots) spread far to the right → high years of use increases cancer risk
•⁠  ⁠First.sexual.intercourse: mixed distribution
•⁠  ⁠Age: spread across both directions
•⁠  ⁠STDs: mostly clustered near zero with some high-feature-value points pushing right
•⁠  ⁠Most features show that higher feature values (red) are associated with positive SHAP values (increased risk)

---

## Final Remarks

*Pros*
•⁠  ⁠Like Shapley Values, SHAP has a solid foundation
•⁠  ⁠SHAP has a fast implementation for tree-based models
•⁠  ⁠SHAP also has other visualizations/explanations: feature dependences, interactions, clustering, etc

*Cons*
•⁠  ⁠KernelSHAP is still slow.
•⁠  ⁠KernelSHAP ignores feature dependences when sampling
•⁠  ⁠Need access to the training data

---

## Suggestion – Overview of XAI Methods

•⁠  ⁠At this point of the course, reading an overview of explanation methods might be insightful. In addition, some methods are very interesting but will not be covered in this course, such as interactive explanations.
•⁠  ⁠The paper by Bennetot et al. (2024) provides a nice overview, including practical examples and datasets.

---

## Reading List (SHAP)

•⁠  ⁠Some slides adapt. Coursera Explainable Machine Learning (XAI) by B. Bent (Duke University)
•⁠  ⁠Molnar, C. (2022). Interpretable Machine Learning. Chapters 9.5 and 9.6
•⁠  ⁠Fernandes, K., Cardoso, J. S., & Fernandes, J. (2017). Transfer learning with partial observability applied to cervical cancer screening. In Pattern Recognition and Image Analysis: 8th Iberian Conference, IbPRIA 2017, Faro, Portugal, June 20-23, 2017, Proceedings 8 (pp. 243-250). Springer International Publishing.
•⁠  ⁠Bennetot, A., Donadello, I., El Qadi El Haouari, A., Dragoni, M., Frossard, T., Wagner, B., ... & Diaz-Rodriguez, N. (2024). A practical tutorial on explainable AI techniques. ACM Computing Surveys, 57(2), 1-44.

