# CHAPTER 5
# SYSTEM IMPLEMENTATION

## 5.1 INTRODUCTION TO IMPLEMENTATION

This chapter describes how the design of Chapter 4 was implemented. The system is written in Python: the deep learning part uses TensorFlow/Keras [18] with EfficientNetV2B0 pre-trained on ImageNet, the classical machine learning part uses scikit-learn [17], and the web application uses a Python HTTP back end with an HTML5, CSS3 and JavaScript front end. The procedure follows a fixed order:

1. Verify the data and audit exact and near-duplicate images (§5.2).
2. Group images by perceptual hash and split with 5-fold StratifiedGroupKFold (§5.3).
3. Extract the 1,280-D embedding and the forensic features, then train the CNN heads, Extra Trees and MLPs fold by fold (§5.5–§5.7).
4. Fit the class-weighted logistic stacker (C = 10) and the Platt scaler (C = 1000) on the out-of-fold outputs, and select the three thresholds (§5.8, §5.10).
5. Evaluate once on the supplied test set, then register the artifacts and deploy behind the inference API (§5.13).

## 5.2 DATASET AND VERIFICATION

The implementation first confirms that the labels match the folder structure, that every image is readable, and that aspect ratios and formats suit the feature-extraction code; with so small a dataset, one corrupt file or mislabelled folder could visibly affect the results.

Exact-file and perceptual-hash checks then look for duplicate and near-related images, since perceptual hashes stay similar after resizing and compression [19]. The audit found no exact train–test overlap, but about 53.74% of the test images (761 of 1,416) are close to training images, 261 of them with identical hashes. This can have an honest cause, such as photographs of the same repair, but it reduces the independence of the evaluation, so the reported metrics are treated as controlled comparisons rather than a production guarantee.

**Table 5.1: Dataset summary**

| Item | Value |
|---|---|
| Training images | 5,200 (200 Fraud, 5,000 Non-Fraud) |
| Class ratio (training) | 25 Non-Fraud : 1 Fraud (fraud rate 3.85%) |
| Supplied test images | 1,416 (93 Fraud, 1,323 Non-Fraud; fraud rate 6.57%) |
| Exact train-test duplicates | 0 |
| Test images close to training images (perceptual) | 761 of 1,416 (about 53.74%) |
| Identical perceptual hashes across splits | 261 images |
| Label convention | 0 = Non-Fraud, 1 = Fraud (Fraud is the positive class) |

*Fig. 5.1: Dataset composition of the training and supplied test sets*

## 5.3 LEAKAGE-AWARE GROUPING AND DATA SPLITTING

A random split would place near-identical photographs in different folds and let the model score well by memorizing them. Each cluster of close perceptual hashes is therefore treated as one group, and the groups drive a 5-fold StratifiedGroupKFold that keeps the class ratio of every fold similar while keeping a whole group in one fold (Figure 5.2).

*Fig. 5.2: Leakage-aware 5-fold grouped validation*

Each fold serves once as the validation fold, so every image is predicted by a model that never saw it or its close relatives. These out-of-fold (OOF) predictions are the only data used to fit the stacker, calibrate the probabilities and choose the thresholds; the supplied test split is used once, at the end, so the final estimate is not biased by threshold tuning.

## 5.4 PREPROCESSING AND AUGMENTATION

Every image is decoded as RGB, validated and resized to 224 × 224 pixels, padded to preserve the aspect ratio so vehicles are not stretched, and normalized for the pre-trained backbone. For the baseline detector, limited augmentation (flipping, rotation, zooming and contrast adjustment) accounts for the variation of viewpoint, lighting and device in real submissions. Inference preprocessing is identical but without random augmentation, so the same image and model version always give the same probability.

## 5.5 CNN FEATURE EXTRACTION AND HEADS

The EfficientNetV2B0 backbone with ImageNet weights converts each image into a feature map, which Global Average Pooling reduces to a 1,280-dimensional embedding. The embedding is computed once per image and stored, which makes the repeated cross-validation fast. The baseline detector feeds it to a single MLP; the hybrid trains one head per grouped fold, so the five predictions can be combined without leakage. A frozen backbone avoids overfitting 200 fraud images and keeps training cheap, and fine-tuning is left as future work, to be attempted only once a grouped improvement can be demonstrated.

## 5.6 CLASS IMBALANCE HANDLING

The 25:1 imbalance is handled in the loss function and in the sampling, never by creating fraud images. The weighted binary cross-entropy used for the MLP is

L_weighted = − w_y [ y·log(p) + (1 − y)·log(1 − p) ]

where y is the true label, p the predicted fraud probability and w_y the class weight. With 5,200 training images the balanced weights are approximately 13 for Fraud (5,200 / (2 × 200)) and 0.52 for Non-Fraud (5,200 / (2 × 5,000)), so one fraud image counts as much as about 25 non-fraud images.

The second mechanism is a rotating balanced ensemble: each of the twenty balanced Extra Trees receives all 200 fraud images but only a rotating subset of non-fraud images, roughly eight majority samples per fraud sample. Across the twenty learners these subsets cover the majority class, so no non-fraud image is permanently deleted and no fraud image is fabricated or interpolated [8]. The project rules are: no SMOTE, no external fraud dataset and no permanent majority-class deletion.

## 5.7 FORENSIC FEATURE BRANCH: EXTRA TREES AND MLP

Besides the learned embedding, the system computes engineered forensic features describing how an image was produced — colour statistics, blur, edge measures, dimensions and similarity features — which can reveal poor-quality, re-photographed, resized or edited images and so complement the semantic content the CNN captures.

Extra Trees, which choose split thresholds at random and average many trees, are robust on small noisy tabular features [13]: five full Extra Trees use all images of each training fold and twenty rotating balanced Extra Trees use the balanced subsets above. Five fraud-weighted MLPs learn non-linear relations among the same features. With the five CNN heads this gives thirty-five components with different inductive biases, which is why their combination is more reliable than any single one.

**Table 5.2: Component models and configuration of the hybrid**

| Component | Count | Input | Notes |
|---|---|---|---|
| CNN heads | 5 (grouped) | 1,280-D EfficientNetV2B0 embedding | One head per grouped fold |
| Extra Trees (full) | 5 | Forensic features | All images of the training folds |
| Extra Trees (rotating balanced) | 20 | Forensic features | All fraud images + about eight rotating majority images per fraud image |
| MLP (fraud-weighted) | 5 | Forensic features | Class weights about 13 (Fraud) and 0.52 (Non-Fraud) |
| Logistic stacker | 1 | Out-of-fold component probabilities | Class-weighted, C = 10 |
| Platt scaler | 1 | Out-of-fold stack scores | Logistic scaling, C = 1000 |
| Thresholds | 3 | Calibrated probabilities | 0.52%, 6.12%, 48.42% |

## 5.8 STACKING AND PLATT CALIBRATION

The components (Table 5.2) give 35 probabilities per image, and a class-weighted logistic regression stacker (C = 10) learns how to weigh them. It is trained only on out-of-fold predictions, so it learns how the components behave on images they have not seen [15]; in-fold predictions would let it trust over-fitted components too much.

Because fraud is rare and the stacker is class-weighted, the raw stack score is not a probability. A Platt scaler — a logistic function fitted on the out-of-fold stack scores with C = 1000 — maps the scores to a calibrated rare-fraud probability [14]. Calibration quality is reported with the Brier score [20], which was 0.0252 for the final hybrid on the supplied test set.

*Fig. 5.3: Training, stacking, calibration and threshold protocol*

## 5.9 EVALUATION METRICS

With Fraud as the positive class, let TP, FP, FN and TN be the fraud images correctly flagged, the legitimate images wrongly flagged, the fraud images missed and the legitimate images correctly passed:

Precision = TP / (TP + FP)    Recall = TP / (TP + FN)

F1 = 2 × Precision × Recall / (Precision + Recall)

Accuracy = (TP + TN) / (TP + TN + FP + FN)    Brier = (1/N) Σ (p_i − y_i)²

ROC-AUC is the area under the curve of recall against the false positive rate and PR-AUC the area under the curve of precision against recall; the latter is more informative when the positive class is rare [21]. Table 5.3 gives the meaning of each metric for a claims department.

**Table 5.3: Interpretation of the evaluation metrics for claims triage**

| Metric | Question it answers | Why it matters here |
|---|---|---|
| Fraud recall | How many fraud images are found? | Missed fraud is a direct financial loss |
| Fraud precision | How many flagged images are really fraud? | Controls investigator workload and customer friction |
| F1-score | Is there a good balance of the two? | Single summary used to select the balanced threshold |
| PR-AUC | How well is fraud ranked above legitimate claims? | Robust to the 25:1 imbalance |
| ROC-AUC | How well are the classes separated overall? | Can look high even when precision is low |
| Brier score | Are the probabilities well calibrated? | Thresholds are only meaningful if probabilities are reliable |
| Accuracy | How many images are classified correctly? | Misleading: 96% is reached by never flagging fraud |

## 5.10 THRESHOLD SELECTION AND OPERATING MODES

A threshold of 0.5 is reproducible but not automatically the best operating point for an insurer. Three thresholds are therefore defined on the out-of-fold calibrated probabilities: broad-screen (0.52%) for very high recall, balanced (6.12%) as the default classification point, and high-confidence (48.42%) for strict-priority escalation.

Every threshold remains a business decision: lowering it increases fraud recall and false positives, raising it reduces workload and increases missed fraud. A deployment should select its thresholds from out-of-fold or validation data under an explicit investigation-capacity constraint, and keep the held-out test set untouched.

## 5.11 EVIDENCE LAYERS: AI-GENERATED IMAGES, EVIDENCE DNA AND GRAD-CAM

**AI-generated image identification.** A separate branch estimates whether an image was generated or manipulated by generative AI. Its output is an auxiliary evidence signal and is not combined with the fraud score. Because forensic methods for diffusion-based images generalize poorly across generators [10] and no benchmark of real and AI-generated vehicle images was available, no quantitative results are reported for this branch.

**Evidence DNA.** A transformation-resistant fingerprint computed from perceptual hashes and patch similarity survives resizing, compression and moderate editing, so the system can find images used in earlier claims [9], [19]. A near-duplicate is a prompt for investigation, not proof of fraud, since honest repeated workshop photographs are also similar.

**Grad-CAM.** A Grad-CAM-style heatmap shows which regions influenced the visual model [11], for interpretability only; it does not prove that fraud took place in a highlighted area. With a per-image quality assessment (blur, resolution, dimensions) and claim-discrepancy information, these layers form the review package presented to the investigator.

## 5.12 WEB APPLICATION AND SECURITY

In the prototype, a request passes through authentication, image validation, model inference, evidence analysis and risk triage before the result appears on the investigator dashboard. Customers receive an evidence receipt and a secure claim passport that supports repeat claims; staff see the prioritized review queue with reasons, uncertainty and audit trail. The workflow is human-led (Figure 5.4): low-risk claims continue through normal processing, medium- and high-risk claims go to an investigator, and a human always makes the final decision.

*Fig. 5.4: Human-in-the-loop claim triage workflow*

The security measures implemented are PBKDF2-HMAC-SHA256 password hashing with salts, opaque session tokens, HttpOnly and SameSite cookies, role-based access control and upload-size validation. A production deployment requires stronger measures, including HTTPS, encryption of stored data, managed identity, multi-factor authentication, secrets management, rate limiting and auditing.

## 5.13 CONTAINERIZATION AND MLOPS STRATEGY

The application, its dependencies and the model artifacts are packaged in a Docker image [22], giving the same behaviour on a developer machine and in the cloud. Azure Container Apps is the intended target; the prototype is Azure-ready, but no public deployment is claimed.

The MLOps strategy has seven steps (Figure 5.5): a **model registry** versions the artifact, feature schema, metrics, owner and approved thresholds; the **inference API** validates uploads, runs the hybrid model and returns the risk with evidence signals; **human review** routes claims by threshold band; **security and audit** controls provide role-based access, request logs, prediction traces, analyst outcomes and rollback; a **shadow release** measures override reasons, latency and queue workload alongside the existing process; **monitoring** tracks PR-AUC, recall, calibration, drift, evidence quality and threshold performance; and **governed retraining** retrains only with labelled outcomes, a grouped holdout, approval and a documented promotion decision.

*Fig. 5.5: MLOps and deployment strategy*

## 5.14 IMPLEMENTATION CHALLENGES AND SOLUTIONS

Table 5.4 summarizes the practical problems solved during implementation and the solution adopted for each.

**Table 5.4: Implementation challenges and solutions**

| Challenge | Consequence if ignored | Solution adopted |
|---|---|---|
| 25:1 class imbalance | Classifier favours Non-Fraud and misses fraud | Class weights (about 13 and 0.52); rotating balanced Extra Trees |
| Near-duplicate images across splits | Optimistic validation and test results | Perceptual groups; StratifiedGroupKFold; honest caveat in reporting |
| Threshold chosen on the test set | Biased final estimate | Thresholds from out-of-fold predictions; test set used once |
| Raw stack scores are not probabilities | Thresholds have no business meaning | Platt scaling; Brier score monitoring |
| Few fraud images | Overfitting of a large CNN | Frozen pre-trained backbone and small heads |
| No benchmark of AI-generated vehicle images | Branch cannot be evaluated | Reported as auxiliary evidence only; benchmark listed as future work |
| Uncertain model output | Wrongful penalty for honest customers | Human-in-the-loop review; no automatic denial |

These choices share one principle: where a shortcut would improve the reported numbers without improving the real behaviour of the system, the project prefers the more honest design.
