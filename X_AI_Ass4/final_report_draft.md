# Explainable AI final report draft

## Introduction

For my final assignment i decided to focus on heart disease prediction using the heart.csv dataset. This is a good use case because it is a real medical problem and the model output can matter a lot for a patient, so just having a prediction is not enough. In this kind of setting the explanation should help someone understand why the model is saying risk is high or low, and also if the explanation looks reasonable from a medical point of view.

My research question is: how well can post-hoc explanation methods help me understand a heart disease classifier, and which type of explanation is most useful for a person who is not an expert in machine learning? I use this question because i want to compare local explanations and global explanations on the same model instead of jumping between many different datasets. I think this makes the report much more clear and also more realistic.

The model i use is a random forest classifier trained on the heart disease data. This model is not super simple like logistic regression, so it makes sense to use post-hoc explanations on top of it. In this report i mainly compare LIME, SHAP, and one new method that was not covered in the lectures: counterfactual explanations. This last one is important for the assignment because it gives me something new besides the lecture methods.

I also use the ideas from the papers i already read about stakeholder needs and cognitive load. The main point i take from them is that an explanation is only useful if the right person can actually understand and use it. So for this report i try to keep the explanation style simple, and i focus on what a student or a doctor could get out of it instead of making it sound too technical.

## Methods

The data is split into train and test sets, and the model is trained on the training part only. The target is whether the person has heart disease or not. For the model i use a random forest because it handles tabular data pretty well and it usually gives decent accuracy without too much tuning.

For the explanations i use three methods:

LIME gives a local explanation for one specific prediction. It works by making small perturbations around one instance and then fitting a simple local surrogate model. In my case this is useful because i can ask why one patient was classified as high risk. The good thing about LIME is that it is easier to read than the full black box model, but the weak part is that the explanation can change if the sampling changes a bit.

SHAP gives feature contributions based on Shapley values. I used it both in a local way, with waterfall plots for single patients, and in a more global way, with beeswarm and bar plots. SHAP is nice because it tells me not only what matters for one person, but also which features are important across the whole dataset. It is more grounded than just a random importance chart, but it can still be slow and it still has issues when features are related to each other.

The new method i add is counterfactual explanations. The basic idea is simple: instead of asking why the model made a prediction, i ask what would need to change for the prediction to change. For a heart disease model this is kind of interesting because it can show a minimal change that flips the output from disease to no disease. I would use a method like DiCE style counterfactuals for this. This is not always super practical in medicine, but it is a strong extra explanation method because it gives an actionable direction, at least in theory.

For evaluation i do not only look at whether the explanation looks pretty. I also think about fidelity, stability, sparsity, and plausibility. Fidelity means how close the local explanation is to the real model behavior. Stability means if small changes in the input give almost same explanation. Sparsity means the explanation should not use too many features at once, because then it gets hard to read. Plausibility means the explanation should still make sense in the real world and not tell the user something impossible.

## Results

The random forest model gives a decent classification result on the heart disease data, so it is good enough for explanation experiments. The exact score depends on the split, but the model seems strong enough that the explanation methods are not being tested on something totally broken.

From the SHAP results, the most important features keep coming up as cp, thalach, oldpeak, and ca. This is one of the main patterns i see in the notebook. cp, which is chest pain type, often pushes the prediction toward disease when it is high or when the category is more risky. thalach, which is maximum heart rate, often pushes in the opposite direction, meaning higher values can lower the predicted risk. oldpeak also matters a lot and tends to push toward disease when it is high. This seems pretty reasonable for a heart disease task and it matches what a person would expect from a medical dataset.

The local SHAP waterfall plots show that different patients can have very different reasons for the same prediction. That is actually important because it means the model is not using one fixed rule for everybody. In one case chest pain may dominate, while in another case oldpeak or thalach can be stronger. The beeswarm plot also shows that the same important features are used across many instances, but the direction can flip depending on the feature value.

LIME gives a similar kind of local story. For a single patient it can point to a few features that pushed the model up or down. In practice i think LIME is easy to show to someone fast, because it feels like a local mini model. But the explanation is a bit more fragile than SHAP. If i rerun it or change the sampling, the exact bars can move a bit.

The counterfactual view is different. Instead of saying cp and oldpeak are important, it asks what would need to be different to get a different prediction. For this heart disease case, this can be useful for thinking about recourse, but it also gets tricky because not every feature is realistically changeable. For example, some medical variables are not things a patient can just edit in real life. So the counterfactual explanation can look nice on paper, but it can also be misleading if i do not check if the changes are actually possible.

Overall the result is that SHAP gave me the clearest global picture, LIME gave me a quick local picture, and counterfactuals gave me a more action-style explanation. I think SHAP was the strongest for showing the structure of the model, but counterfactuals were the most interesting because they are not covered in the lectures and they connect more directly to decision support.

## Discussion

The biggest pitfall in this whole project is that explanations are not the same thing as truth. A SHAP bar or a LIME bar can look convincing, but that does not mean the model is really using the same logic as a doctor would use. It only means the explanation is approximating the model behavior. So i should not say the explanation proves the model is correct.

Another issue is feature dependence. The heart dataset has variables that are probably related to each other, and SHAP or LIME can struggle when features are correlated. This means the feature importance can be a little unstable or misleading. Counterfactuals also have a problem here because the suggested change might break the relationship between features and make an impossible patient.

There is also an ethical side. Since this is medical data, the explanation should not give false confidence. If the model says someone is high risk, a pretty explanation can make the result look more trustworthy than it really is. That is dangerous if people start using it like it is a diagnosis. The explanation should support a decision, not replace medical judgement.

From a stakeholder view, i think different people need different explanation styles. A patient might want a very simple answer, like what changed the risk the most. A doctor may want a more technical picture and maybe also want to check if the explanation is stable across cases. This is why the paper about stakeholder needs is useful, because it reminds me that one explanation does not fit everybody.

The cognitive load paper is also relevant because if i give too many features or too much technical detail, the explanation becomes harder instead of easier. So for the final report i should keep the explanations short and focus on the main features only. That is also why the counterfactuals need care, because too many changed features would be hard to follow.

For evaluation, i think the best thing would be to report fidelity and stability for LIME/SHAP, and validity, proximity, and diversity for the counterfactuals. If i had more time, i would also do a small user study where a few people compare the explanation types and say which one they understand better. That would be more convincing than only showing plots.

The code for the project should be uploaded to a public GitHub or GitLab repository and cited in the final paper. It should also include a small README with how to run the notebook or script. The pitch presentation/video should then summarize the use case, the model, the explanations, and the main take-away in a short and simple way.

## Highly cited papers i can use

I looked a bit more for papers that are really cited a lot in this area, so these are probly the safest ones to mention in the final version. The citation counts below are from OpenAlex and i checked them on 7 April 2026, so they can change later a bit.

- Arrieta et al. (2020), *Explainable Artificial Intelligence (XAI): Concepts, taxonomies, opportunities and challenges toward responsible AI* - about 8400 citations
- Lundberg and Lee (2017), *A Unified Approach to Interpreting Model Predictions* - about 7622 citations
- Ribeiro, Singh, and Guestrin (2016), *Why Should I Trust You? Explaining the Predictions of Any Classifier* - about 4905 citations
- Dwivedi et al. (2022), *Explainable AI (XAI): Core Ideas, Techniques, and Solutions* - about 1059 citations
- Mothilal, Sharma, and Tan (2020), *Explaining machine learning classifiers through diverse counterfactual explanations* - about 1011 citations
- Wachter, Mittelstadt, and Russell (2017), *Counterfactual Explanations Without Opening the Black Box* - about 561 citations

For my topic, the most useful combo is probly Ribeiro for LIME, Lundberg and Lee for SHAP, and then Wachter plus Mothilal for counterfactual explanations. That gives me both classic lecture methods and the new method with solid references.

## References

Wachter, S., Mittelstadt, B., & Russell, C. (2017). Counterfactual explanations without opening the black box: Automated decisions and the GDPR.

Mothilal, R. K., Sharma, A., & Tan, C. (2020). Explaining machine learning classifiers through diverse counterfactual explanations.

Ustun, B., Spangher, A., & Liu, Y. (2019). Actionable recourse in linear classification.

Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). Why should i trust you? Explaining the predictions of any classifier.

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions.

Arrieta, A. B., Díaz-Rodríguez, N., Del Ser, J., Bennetot, A., Tabik, S., Barbado, A., and others. (2020). Explainable artificial intelligence (XAI): Concepts, taxonomies, opportunities and challenges toward responsible AI.

## Code repository

the code for this project is now public here: https://github.com/FerdinandPaar/xai-heart-disease-project

i can cite this repo in the final paper, and the README already gives the basic run command. i still need to add the exact titles of the stakeholder needs and cognitive load papers if i want the references section to be fully complete.
