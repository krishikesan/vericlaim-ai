# CHAPTER 5 — SYSTEM IMPLEMENTATION

## 5.1 INTRODUCTION TO IMPLEMENTATION

This chapter describes how the Chapter 4 design was implemented. The system is written in Python, using TensorFlow/Keras [18] with EfficientNetV2B0 pre-trained on ImageNet, scikit-learn [17] for the classical models, and a Python HTTP back end with an HTML5, CSS3 and JavaScript front end. The sections below follow the pipeline in order, from data verification to threshold selection; the supplied test set is evaluated once, at the end. Appendix B shows the deployed prototype.

## 5.2 DATASET AND VERIFICATION

Before training, the implementation confirms that labels match the folder structure, that every image is readable and that formats suit the feature-extraction code. Exact-file and perceptual-hash checks then look for duplicates and near-related images, since perceptual hashes survive resizing and compression [19]. The audit found no exact train–test overlap, but about 53.74% of the test images (761 of 1,416) are close to training images, 261 with identical hashes. This can be honest, such as photographs of the same repair, but it weakens the independence of the evaluation, so the metrics are treated as controlled comparisons rather than a production guarantee.

**Table 5.1: Dataset summary**

| Item | Value |
|---|---|
| Training images | 5,200 (200 Fraud, 5,000 Non-Fraud); 25:1, fraud rate 3.85% |
| Supplied test images | 1,416 (93 Fraud, 1,323 Non-Fraud); fraud rate 6.57% |
| Exact train-test duplicates | 0 |
| Test images perceptually close to training images | 761 of 1,416 (53.74%), 261 with identical hashes |
| Label convention | 0 = Non-Fraud, 1 = Fraud (Fraud is the positive class) |

![Dataset composition](chapter5_screenshots/fig5_1_dataset_composition.jpeg){width=44%}

*Fig. 5.1: Dataset composition of the training and supplied test sets*

## 5.3 LEAKAGE-AWARE GROUPING AND DATA SPLITTING

A random split would scatter near-identical photographs across folds and let the model score well by memorizing them. Each cluster of close perceptual hashes is therefore one group, and the groups drive a 5-fold StratifiedGroupKFold that preserves each fold's class ratio while keeping a whole group inside one fold (Figure 5.2). Every image is then predicted by a model that never saw it or its close relatives, and these out-of-fold (OOF) predictions are the only data used to fit the stacker, calibrate the probabilities and choose the thresholds.

![Leakage-aware grouped validation](chapter5_screenshots/fig5_2_grouped_validation.png){width=44%}

*Fig. 5.2: Leakage-aware 5-fold grouped validation*

## 5.4 PREPROCESSING AND AUGMENTATION

Every image is decoded as RGB, validated, resized to 224 × 224 pixels with padding to preserve the aspect ratio, and normalized for the pre-trained backbone; the baseline detector adds limited augmentation (flipping, rotation, zooming, contrast) for the variation of viewpoint, lighting and device in real submissions. Inference preprocessing is identical but without augmentation, so the same image and model version always give the same probability.

## 5.5 CNN FEATURE EXTRACTION AND HEADS

EfficientNetV2B0 with ImageNet weights converts each image into a feature map, which Global Average Pooling reduces to a 1,280-dimensional embedding, computed once per image and stored so the repeated cross-validation stays fast. The baseline feeds it to a single MLP; the hybrid trains one head per grouped fold. A frozen backbone avoids overfitting 200 fraud images; fine-tuning is future work.

## 5.6 CLASS IMBALANCE HANDLING

The 25:1 imbalance is handled in the loss function and in the sampling, never by creating fraud images. The weighted binary cross-entropy used for the MLP is

L_weighted = − w_y [ y·log(p) + (1 − y)·log(1 − p) ]

where y is the true label, p the predicted fraud probability and w_y the class weight. The balanced weights are about 13 for Fraud (5,200 / (2 × 200)) and 0.52 for Non-Fraud (5,200 / (2 × 5,000)), so one fraud image counts as much as about 25 non-fraud images. The second mechanism is a rotating balanced ensemble: each of the twenty balanced Extra Trees receives all 200 fraud images and about eight rotating majority samples per fraud sample, so the majority class is covered without permanent deletion and without fabricating fraud images [8]. The rules are: no SMOTE, no external fraud dataset, no permanent majority-class deletion.

## 5.7 FORENSIC FEATURE BRANCH: EXTRA TREES AND MLP

The system also computes engineered forensic features — colour statistics, blur, edge measures, dimensions and similarity — which expose poor-quality, re-photographed, resized or edited images. Extra Trees are robust on small noisy tabular features [13]: five full, and twenty rotating balanced on the subsets above. Five fraud-weighted MLPs learn non-linear relations among the same features. With the five CNN heads this gives thirty-five components with different inductive biases (Table 5.2).

**Table 5.2: Component models and configuration of the hybrid**

| Component | Count | Input | Notes |
|---|---|---|---|
| CNN heads | 5 | 1,280-D embedding | One head per grouped fold |
| Extra Trees (full) | 5 | Forensic features | All images of the training folds |
| Extra Trees (rotating balanced) | 20 | Forensic features | All fraud images + ~8 rotating majority images each |
| MLP (fraud-weighted) | 5 | Forensic features | Class weights ~13 (Fraud), 0.52 (Non-Fraud) |
| Logistic stacker | 1 | OOF component probabilities | Class-weighted, C = 10 |
| Platt scaler | 1 | OOF stack scores | Logistic scaling, C = 1000 |
| Thresholds | 3 | Calibrated probabilities | 0.52%, 6.12%, 48.42% |

## 5.8 STACKING AND PLATT CALIBRATION

The components give 35 probabilities per image, and a class-weighted logistic stacker (C = 10) learns how to weigh them, trained only on out-of-fold predictions so it sees how they behave on unseen images [15]. Because fraud is rare and the stacker is class-weighted, the raw score is not a probability: a Platt scaler fitted on the out-of-fold stack scores (C = 1000) maps it to a calibrated rare-fraud probability [14]. Calibration is reported with the Brier score [20], 0.0252 for the final hybrid on the supplied test set.

![Training and calibration protocol](chapter5_screenshots/fig5_3_training_protocol.jpeg){width=44%}

*Fig. 5.3: Training, stacking, calibration and threshold protocol*

## 5.9 EVALUATION METRICS

Fraud is the positive class. Precision, recall, F1, accuracy, ROC-AUC, PR-AUC and the Brier score are reported with their standard definitions; PR-AUC is the more informative ranking measure when fraud is rare [21]. Table 5.3 gives their meaning for a claims department.

**Table 5.3: Interpretation of the evaluation metrics for claims triage**

| Metric | Question it answers | Why it matters here |
|---|---|---|
| Fraud recall | How many fraud images are found? | Missed fraud is a direct financial loss |
| Fraud precision | How many flagged images are really fraud? | Controls investigator workload and customer friction |
| PR-AUC | How well is fraud ranked above legitimate claims? | Robust to the 25:1 imbalance |
| Brier score | Are the probabilities well calibrated? | Thresholds are meaningful only if probabilities are reliable |
| Accuracy | How many images are classified correctly? | Misleading: 96% is reached by never flagging fraud |

## 5.10 THRESHOLD SELECTION AND OPERATING MODES

A threshold of 0.5 is reproducible but not automatically the best operating point for an insurer. Three thresholds are therefore defined on the out-of-fold calibrated probabilities: broad-screen (0.52%) for very high recall, balanced (6.12%) as the default, and high-confidence (48.42%) for strict-priority escalation (Appendix B). Each remains a business decision: lowering a threshold increases fraud recall and false positives, raising it reduces workload and misses more fraud. A deployment should set thresholds from out-of-fold or validation data under an explicit investigation-capacity constraint and keep the test set untouched. Where a shortcut would improve the reported numbers without improving the real behaviour of the system, the project prefers the more honest design.
