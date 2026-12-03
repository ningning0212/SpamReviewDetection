# Detecting Spam Reviews on Vietnamese E-Commerce Platforms

**Feature engineering, classification and rating-distortion analysis on ViSpamReviews v2**

Group project for **Data Mining (IST 4520)**, National Economics University (NEU), Hanoi, November 2026.
Instructor: Nguyễn Trọng Nghĩa · Programme: Business Analytics

📄 Full report: [`report/Group3_SpamReviewDetection_FinalReport.pdf`](report/Group3_SpamReviewDetection_FinalReport.pdf)
📓 Code: [`ViSpamReviews.ipynb`](ViSpamReviews.ipynb)

---

## Overview

Spam reviews make online product reviews less reliable, but star ratings alone barely separate spam from genuine reviews: in our data, **92.3%** of genuine reviews and **93.7 to 97.6%** of spam reviews have five stars.

We use **ViSpamReviews v2** (19,870 Vietnamese reviews from Shopee and Tiki, 26.5% labeled spam) to test whether 40 interpretable engineered features add value on top of a bag-of-words text representation. We also examine how the signals differ across spam types, and how much labeled spam shifts product rating averages.

### Research questions

| RQ | Question |
|----|----------|
| **RQ1** | To what extent do engineered features improve spam review detection compared with text-only representations? |
| **RQ2** | How do discriminative signals and classification performance differ across spam categories? |
| **RQ3** | To what extent do labeled spam reviews distort product rating averages, and which product categories are most affected? |

### Label scheme

| Label | Meaning |
|-------|---------|
| NON-SPAM | A regular review of the product |
| SPAM-1 | Fake review that misleads (unjustified praise or criticism) |
| SPAM-2 | Review only of the brand, manufacturer or seller |
| SPAM-3 | Non-review (promotion, off-topic or meaningless content) |

---

## Key results

### RQ1: engineered features improve detection

The study compares three setups. Each uses the same data splits, algorithms and fixed hyperparameters:

- **A**: TF-IDF only (14,936 dimensions)
- **B**: the 40 engineered features only
- **C**: A + B combined (14,976 dimensions)

TEST results (binary task: LightGBM; four-class task: XGBoost; 95% bootstrap CI):

| Task | Setup | Macro-F1 | 95% CI | Accuracy | AUC |
|------|-------|---------:|--------|---------:|----:|
| Binary | A | 0.7801 | [0.7648, 0.7944] | 0.8342 | 0.8659 |
| Binary | B | 0.8043 | [0.7887, 0.8190] | 0.8573 | 0.8774 |
| Binary | **C** | **0.8550** | [0.8421, 0.8679] | 0.8905 | 0.9360 |
| Four-class | A | 0.6416 | [0.6068, 0.6743] | 0.7854 | 0.8845 |
| Four-class | B | 0.6089 | [0.5674, 0.6458] | 0.8417 | 0.8683 |
| Four-class | **C** | **0.7417** | [0.7074, 0.7719] | 0.8739 | 0.9314 |

- In a paired bootstrap that resamples products, the gain of C over A is **+0.075** (binary) and **+0.100** (four-class). Both intervals exclude zero.
- The gain still holds after removing the duplicate-count feature, after removing the 16 platform, category and sales features, and on a product-disjoint split.
- With no pretraining and only a CPU, setup C reaches macro-F1 in the same range as published PhoBERT results (binary 0.8558 to 0.8722, four-class 0.7156 to 0.7349).

![RQ1](figures/f2c_rq1.png)

### RQ2: signals differ by spam type

- **SPAM-3** (non-reviews) is easiest to spot from review length and low relatedness to the product (F1 0.852).
- **SPAM-1** depends mainly on product relatedness. Its estimates are unstable because there are only 54 TEST reviews.
- **SPAM-2** has no dominant signal and is the weakest class (F1 0.557). These reviews look like ordinary comments about delivery or the seller.

![Per-class importance](figures/f3_importance.png)

### RQ3: labeled spam shifts ratings only slightly

- Removing labeled spam lowers the sample mean rating by **0.026 stars** (95% CI 0.020 to 0.032).
- About 44% of this gap comes from the platform mix. With platform held fixed, the gap is **0.015 stars** (0.010 to 0.019).
- **Vehicles** is the most affected category (0.063 stars with platform held fixed).

![RQ3](figures/f4_rq3.png)

> The results are descriptive. The labels are annotator judgments, and the findings do not establish causal or coordinated manipulation.

---

## Method at a glance

```
ViSpamReviews v2 (TRAIN 14,306 · DEV 1,590 · TEST 3,974)
        │
        ├── Vietnamese preprocessing: NFC, tone marks, URL/emoji removal,
        │   repeated letters, 114-entry teencode map, underthesea word
        │   segmentation, stopwords (negations kept)
        │
        ├── 13 stylistic features   (raw text)
        ├──  5 content features     (cleaned text + lexicons)
        ├── 22 product features     (metadata + cleaned text, TRAIN-fitted, leave-one-out rating reference)
        └── TF-IDF                  (uni+bigrams, fitted on TRAIN)
                │
   Setups A / B / C × 8 algorithms × 2 tasks (48 models)
   Train on TRAIN → select on DEV → score once on TEST
                │
   Bootstrap CIs · McNemar · paired product-level bootstrap
   Permutation importance · group ablation · robustness checks

RQ3 (separate branch): rating gap from original labels, product-level cluster bootstrap
```

**Algorithms:** Multinomial Naive Bayes, Logistic Regression, Linear SVC, k-NN, Decision Tree, Random Forest, XGBoost and LightGBM. Class imbalance is handled with class weighting, which was chosen on DEV over SMOTE and no correction.

**Leakage control:** every transformer, scaler and product statistic is fitted on TRAIN only. Five leakage checks are executed in the notebook, not just asserted. A model trained on shuffled labels scores near chance (binary macro-F1 0.52).

---

## Repository structure

```
ViSpamReviews/
├── ViSpamReviews.ipynb        # Full pipeline: data → features → models → RQ1–RQ3 → robustness
├── requirements.txt           # Python dependencies
├── report/
│   └── Group3_SpamReviewDetection_FinalReport.pdf
├── figures/                   # Figures exported from the notebook (see list below)
├── data/                      # (not tracked) train.csv, dev.csv, test.csv, downloaded at run time
└── results/                   # (not tracked) CSV/JSON outputs written by the notebook
```

### Notebook sections

| § | Content |
|---|---------|
| 0–1 | Setup, data download and data checks |
| 2 | Vietnamese preprocessing and stylistic/content features |
| 3 | Product-level features and five leakage checks |
| 4 | Exploratory analysis (class mix, feature contrasts, correlation, single-feature AUC) |
| 5 | Classification: baselines, DEV selection grid, setups A/B/C, imbalance, TEST evaluation, errors, ROC/PR, compute cost (**RQ1**) |
| 6 | Per-class permutation importance, word coefficients, group ablation (**RQ2**) |
| 7 | Rating distortion overall, by category and by platform (**RQ3**) |
| 8 | Robustness: product-disjoint split, label shuffling |
| 9–10 | Summary tables, conclusions and presentation notes |
| 11 | Revision analyses: paired tests, own-best algorithms, thresholds, platform-fixed gap, duplicate-count sensitivity, grouped importance, paper figures |

---

## How to run

**Option 1: Google Colab (recommended)**

1. Open `ViSpamReviews.ipynb` in Colab.
2. Run all cells. The first cell installs the dependencies and downloads `train.csv`, `dev.csv` and `test.csv` from Google Drive into `/content/data`.

**Option 2: Local**

```bash
git clone https://github.com/<your-username>/ViSpamReviews.git
cd ViSpamReviews
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook ViSpamReviews.ipynb
```

If the automatic Drive download fails, download the three ViSpamReviews v2 CSV files manually and put them in `data/`. The required columns are `link, rating, comment, category, product_name, description, num_sold, num_review, label, spam_label`.

**Notes**

- Python 3.11, random seed 42. The DEV selection grid takes about 10 to 15 minutes on CPU.
- The notebook keeps pandas' classic object string type (`future.infer_string = False`). With the pyarrow-backed string type, the whitespace normalization behind `sf_dup_count` behaves differently and some scores shift slightly.

---

## Figures

| File | Content |
|------|---------|
| `f1_eda`, `f1a_class_mix` | Class distribution by split and platform |
| `f1b_feature_distributions`, `f1d_contrast`, `f1f_class_signatures` | How features differ across classes |
| `f1c_correlation` | Feature correlation |
| `f1e_single_feature_auc` | Best single-feature AUC per spam type |
| `f2a_dev_grid`, `f2b_cost` | DEV selection grid and training cost |
| `f2c_rq1`, `f2c2_gain_by_model` | Setups A/B/C and gain by algorithm (RQ1) |
| `f2d_imbalance` | Imbalance strategies |
| `f2e_test_ci` | TEST macro-F1 with bootstrap CIs |
| `f2f_confusion` | Confusion matrices |
| `f2g_roc_pr`, `f2h_threshold`, `f2j_score_calibration` | ROC/PR curves, thresholds, calibration |
| `f2i_error_by_length` | Error rate by review length |
| `f3_importance`, `f3b_heatmap_importance`, `f3e_group_importance` | Per-class permutation importance (RQ2) |
| `f3c_word_coefficients` | Most informative words per class |
| `f3d_ablation` | Feature-group ablation |
| `f4_rq3`, `f4b_rq3_category_product`, `f4c_rating_before_after` | Rating distortion (RQ3) |
| `f5_robustness`, `f5b_label_shuffle` | Robustness checks |

---

## Team (Group 3)

| Member | Student ID | Main tasks |
|--------|-----------|------------|
| Bùi Quang Vinh | 11230786 | Modeling: TF-IDF and setups A/B/C, 8 algorithms, imbalance handling, evaluation, error analysis, robustness checks |
| Ninh Ngọc Anh | 11230734 | Product feature engineering (22 features), TRAIN-based construction, leakage-control checks, rating-distortion analysis (RQ3) |
| Nguyễn Thị Thu Phương | 11230770 | EDA and RQ2: class distribution, spam characteristics, feature importance, validation, report writing, visualization, slides |
| Đỗ Thu Uyên | 11230785 | Vietnamese preprocessing, stylistic and content features, TF-IDF representations and setup configurations |

The work was shared equally among the four members. The notebook was originally published at [quangvinh0701/ViSpamReviews](https://github.com/quangvinh0701/ViSpamReviews).

---

## Dataset and references

- **ViSpamReviews v2**: C. V. Dinh and S. T. Luu. *Metadata integration for spam reviews detection on Vietnamese e-commerce websites.* International Journal of Asian Language Processing, 2024. [arXiv:2405.13292](https://arxiv.org/abs/2405.13292)
- **ViSpamReviews**: C. V. Dinh, S. T. Luu and A. G.-T. Nguyen. *Detecting spam reviews on Vietnamese e-commerce websites.* ACIIDS 2022. [arXiv:2207.14636](https://arxiv.org/abs/2207.14636)

The dataset belongs to its original authors and is not redistributed in this repository. The full reference list is in the report.
