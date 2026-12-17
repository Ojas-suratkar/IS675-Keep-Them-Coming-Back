# Keep Them Coming Back: the complete project record

**IS 675 · Team 8** (Ojas Suratkar, Riya Pradhan, Pranaykumar Panchal, Vidhi Doshi)
**Data:** H&M Personalized Fashion Recommendations (Kaggle, H&M Group, 2022). Academic, non-commercial use only; raw files are not redistributed.

This file is the full record of the project: every dataset, every processing step, every model (with its settings), every evaluation metric, and every result. It ends with how the parts connect, where the image model matters, the limits, and how to rerun everything. For a shorter narrative, see [PROJECT_REPORT.md](PROJECT_REPORT.md).

---

## Contents

0. [The project at a glance](#0-the-project-at-a-glance)
1. [The business problem](#1-the-business-problem)
2. [Data collection](#2-data-collection)
3. [Data understanding](#3-data-understanding)
4. [Data preparation](#4-data-preparation-01_data_preppy)
5. [Image models: reading products from photos](#5-image-models-reading-products-from-photos-02_image_modelspy)
6. [What the photo fingerprint knows](#6-what-the-photo-fingerprint-knows-06-and-07)
7. [Basket analysis](#7-basket-analysis-03_basket_analysispy)
8. [Recommender v1: purchase history](#8-recommender-v1-purchase-history-04_recommender_modelspy)
9. [Brand-new products (cold start)](#9-brand-new-products-cold-start-05_cold_start_bridgepy)
10. [The complete recommender system](#10-the-complete-recommender-system-08_full_recommenderpy)
11. [Where the image model matters, stage by stage](#11-where-the-image-model-matters-stage-by-stage)
12. [Evaluation metrics explained](#12-evaluation-metrics-explained)
13. [Preventing leakage and keeping the test fair](#13-preventing-leakage-and-keeping-the-test-fair)
14. [Earlier work and how it connects](#14-earlier-work-and-how-it-connects)
15. [Limits and next steps](#15-limits-and-next-steps)
16. [How to reproduce](#16-how-to-reproduce)
17. [File map](#17-file-map)
18. [Glossary](#18-glossary)

---

## 0. The project at a glance

| | |
|---|---|
| **Goal** | Get H&M customers to come back and buy, by knowing *who* is drifting away and *what* to show each person |
| **Data** | 1.37 M customers, 31.8 M purchases (Sep 2018 – Sep 2020), 105,542 products, 105,100 product photos |
| **Photo model (deep learning)** | ResNet-18 (ImageNet-pretrained), fine-tuned to predict 5 attributes at once from a 128 px photo; beat 5 other models |
| **What the photo model also learned** | 93 product details (median AUC 0.91), 61 product types (71% top-1), season, price level |
| **Tabular models** | Churn model (LightGBM, AUC 0.70); customer features; segment best-sellers for new customers |
| **Recommender** | Candidate generation (~55 per customer) + LightGBM ranker (63 features) using history, customer table, catalog and photos |
| **Main metric** | MAP@12: how well the 12 recommendations match what the customer actually bought next week |
| **Headline result** | MAP@12 **0.0287** for all 68,984 test-week buyers vs 0.0087 for best-sellers (**3.3×**); returning customers **0.0367** vs 0.0092 (**4.0×**) |
| **In plain numbers** | 13.6% of returning customers bought at least one of their 12 recommendations, vs 6.5% with best-sellers (about 3,500 more people in one week) |
| **What each source adds** | Purchase history: the backbone. Customer table: +2.3%. Photo look-alikes: +1.9%. Photo details and the churn score add nothing to ranking |
| **Brand-new products** | Ranking only new arrivals, photo similarity beats catalog labels by 25–68% (both weeks). In 2 reserved slots of a normal list, description details lead (2.9%), photos come second (2.1%), labels last (1.6%) |
| **Hardware** | Apple M4 laptop, 16 GB RAM, GPU via MPS; the whole pipeline runs in about 40 minutes |

**The pipeline in one picture:**

```mermaid
flowchart LR
    K["Kaggle files: customers, transactions, articles, photos"] --> P["01 Data prep"]
    P --> IMG["02 Image models (ResNet-18)"]
    P --> BASK["03 Basket rules"]
    IMG --> REC1["04 Recommender v1"]
    BASK --> REC1
    IMG --> COLD["05 New-product bridge"]
    IMG --> DEEP["06 What the fingerprint knows"]
    IMG --> BANK["07 Attribute bank"]
    REC1 --> FULL["08 Complete system"]
    BANK --> FULL
    COLD --> FULL
    FULL --> OUT["Top 12 per customer + who to contact"]
```

---

## 1. The business problem

H&M sells more than 100,000 products and launches 400 to 1,000 new ones every week (`eda_new_products.png`). Two problems hurt repeat business:

1. **Customers drift away.** About 7 in 10 customers who shopped recently do not buy again within the next month. A store wants to spot them early and give them a reason to return.
2. **The right product is hard to find.** With so many products, and so many new ones, customers need personal recommendations. A recommender that only knows sales history cannot handle brand-new products, because they have none.

**Our approach** follows the CRISP-DM steps:
- business understanding, data understanding, data preparation, modelling, evaluation
- **two data worlds**:
  - tabular (customers and their purchases)
  - images (product photos)
- the project tests whether, and where, the photo model helps the tabular one

**The questions we answer:**
- Can a computer read a product's attributes from its photo, including for products launched after training?
- Can we predict what each customer will buy next week, and beat "show everyone the best-sellers"?
- Which data source contributes what: purchase history, the customer table, or the photos?
- Can photos stand in for missing catalog data on brand-new products?

---

## 2. Data collection

**Source:** the Kaggle competition *H&M Personalized Fashion Recommendations* (2022), downloaded as one zip (`h-and-m-personalized-fashion-recommendations.zip`, about 31 GB with photos) plus `transactions_train.csv` (3.5 GB).

| File | One row per | Rows | Key columns we used |
|---|---|---|---|
| `customers.csv` | customer | 1,371,980 | `customer_id`, `age`, `club_member_status`, `fashion_news_frequency`, `FN`, `Active` |
| `transactions_train.csv` | purchased item | 31,788,324 (Sep 20, 2018 – Sep 22, 2020) | `t_dat` (date), `customer_id`, `article_id`, `price` (scaled by Kaggle), `sales_channel_id` (1 store, 2 online) |
| `articles.csv` | product | 105,542 | `article_id`, `product_code` (the design), `product_type_name`, `product_group_name`, `colour_group_name`, `graphical_appearance_name` (pattern), `index_group_name` (who it is for), `garment_group_name`, `detail_desc` (written description) |
| `images/` (in the zip) | product photo | 105,100 | one JPG per `article_id`, in folders named by its first 3 digits |

**How the files link:**

```mermaid
flowchart LR
    C["customers.csv: who"] -- customer_id --> T["transactions_train.csv: who bought what, when, price, channel"]
    T -- article_id --> A["articles.csv: catalog labels + written description"]
    A -- article_id --> I["images/: product photo"]
```

**Rules we followed:**
- Data is used for academic purposes only.
- Raw files and processed data (`final_data/`) are kept out of git (`.gitignore`).
- Only code, result tables and charts are shared.

---

## 3. Data understanding

### Customers (`customers.parquet`)
- **1,371,980 customers.**
- **Age:** median 32; missing for 1.2%.
- **Club status:** ACTIVE 1,272,491; PRE-CREATE 92,960; LEFT CLUB 467; missing 6,062.
- **Fashion news:** None 877,711; Regularly 477,416; Monthly 842; missing 16,011.

### Transactions (kept window: May 1 – Sep 22, 2020)
- 31,788,324 purchases scanned. **6,513,285** kept from May 1, 2020: enough for 12 weeks of history before every target week.
- 666,818 customers and 48,775 products appear in the kept window.
- **66.5% of purchases were online:** 2020 was a pandemic year, with stores often closed.
- Weekly sales are shown in `eda_weekly_sales.png`. The four target weeks are shaded.

### Products and photos
- 105,542 products; 105,100 have a photo.
- Hundreds of brand-new products launch every week (`eda_new_products.png`).
- **Image targets are imbalanced:**
  - product groups are balanced by our sampling
  - colours and patterns are not: "Solid" is 47% of patterns and "Black" is the largest named colour at 22% (`eda_image_targets.png`)

### Baskets (Jun 2 – Aug 25, 2020)
- 1.17 million baskets (one customer, one day).
- 3.5 items per basket on average; 73% have 2 or more items.

---

## 4. Data preparation (`01_data_prep.py`)

| Step | What happens | Why |
|---|---|---|
| 1. Compact IDs | `customer_id` (64-character hash) → integer `cust`; `article_id` → integer `art` | Faster joins, less memory |
| 2. First sale day | For every product, the first day it ever sold (scanning all 31.8 M rows) | Defines "new product" and "item age" |
| 3. Keep recent transactions | Purchases from May 1, 2020, with `day` (days since Jan 1, 2020), `price`, `online` flag | 12 weeks of history before every target week |
| 4. Clean customers | Missing club/news → "UNKNOWN"; FN/Active missing → 0 | Models need complete inputs |
| 5. Image dataset | Product groups with ≥ 1,000 products (9 groups, "Unknown" excluded); up to 3,000 random products per group, from products launched before Aug 26 | Balanced groups for training |
| 6. Image labels | 5 targets; rare classes become "Other" (top 30 types, top 12 colours, top 8 patterns) | Enough examples per class |
| 7. Image splits | 70% train / 15% validation / 15% test, stratified by product group | Fair evaluation |
| 8. New-product test set | All photographed products in those groups first sold on or after **Aug 26, 2020** (3,364): **never used for training or tuning** | Tests cold start honestly |
| 9. Photo cache | Every photo needed (dataset + every product sold since May 1): resized to fit 128 × 128, centred on white, stored as one array | 61,964 photos read once (8 processes), then loaded instantly |
| 10. EDA charts | Weekly sales, weekly launches, image target balance | Data understanding |

**Image dataset sizes:**
- 25,136 sampled photos: 17,595 train, 3,770 validation, 3,771 test
- plus 3,364 new products, used for testing only
- total 28,500

**The 9 product groups:** Accessories, Garment Full body, Garment Lower body, Garment Upper body, Nightwear, Shoes, Socks & Tights, Swimwear, Underwear.

**The 5 image targets:**

| Target | Classes | Classes used |
|---|---|---|
| Product group | 9 | the 9 groups above |
| Product type | 31 | top 30 types + Other |
| Colour | 13 | Beige, Black, Blue, Dark Blue, Dark Grey, Dark Red, Grey, Light Beige, Light Blue, Light Pink, Red, White + Other |
| Pattern | 9 | All over pattern, Denim, Lace, Melange, Mixed solid/pattern, Placement print, Solid, Stripe + Other |
| Who it is for (index group) | 5 | Ladieswear, Menswear, Baby/Children, Divided (teen), Sport |

**Time windows used everywhere** (day 0 = Jan 1, 2020):

| Window | Dates (2020) | Used for |
|---|---|---|
| Transactions kept | May 1 – Sep 22 | features |
| Basket rules | Jun 2 – Aug 25 | 12 weeks before every target week |
| Training week 1 | Aug 26 – Sep 1 | recommender training |
| Training week 2 | Sep 2 – 8 | recommender training |
| Validation week | Sep 9 – 15 | choosing models and settings |
| **Test week** | **Sep 16 – 22** | **final results** |
| History per target week | 84 days before it | customer and item features |
| "New product" cutoff | first sold on/after Aug 26 | never seen by the image models |
| Churn snapshot | Jul 22 (label Jul 22 – Aug 18) | churn model training |

---

## 5. Image models: reading products from photos (`02_image_models.py`)

### 5.1 The task

Input: one product photo. Output: 5 labels (group, type, colour, pattern, who it is for). Six models were compared on the same splits.

### 5.2 Classic machine learning on hand-made features

Each photo is described by **438 hand-made numbers**, computed on a 64 × 64 version of the photo:

| Feature block | Numbers | What it captures |
|---|---|---|
| Colour histograms (hue 18, saturation 8, brightness 8 bins), product pixels only | 34 | colour |
| HOG-style edge histograms (4 × 4 cells × 9 directions) | 144 | shape and outline |
| 16 × 16 grey thumbnail | 256 | rough silhouette |
| Share of the image covered by the product | 1 | size and shape |
| Mean red, green, blue of the product | 3 | dominant colour |

**Models and tuning.** Each model is tuned on product group, by validation macro-F1. The best settings are then reused for all 5 targets.

| Model | Settings tried | Picked | Validation F1 |
|---|---|---|---|
| Logistic Regression | C ∈ {0.1, 1} (inputs standardised) | C = 0.1 | 0.690 |
| Decision Tree | max depth {10, 16, none} × min leaf {5, 20} | depth 16, leaf 20 | 0.574 |
| Random Forest | 3 configurations (200–300 trees, depth, features per split) | 200 trees, no depth limit, √features | 0.762 |
| Gradient Boosted Trees (LightGBM) | learning rate {0.05, 0.1} × leaves {15, 31}; 600 trees max, early stopping | lr 0.05, 15 leaves | 0.803 |

### 5.3 Small CNN from scratch (PyTorch)

- **Input:** 64 × 64 photo, normalised.
- **Body:** 4 blocks, each [3×3 convolution → batch norm → ReLU → 3×3 convolution → batch norm → ReLU → 2×2 max-pool]. Channel widths 32 → 64 → 128 → 256, then global average pooling.
- **Heads:** dropout 0.3, then one linear layer per target (5 heads).
- **Tuning:** 4 configurations (optimiser, learning rate, batch size, depth, dropout), each trained for 3 epochs on half the training data. The best was **Adam, lr 0.002, batch 128, 4 blocks, dropout 0.3** (validation mean accuracy 0.588).
- **Full training:** up to 14 epochs, early stopping after 3 epochs without improvement. 294 s.

### 5.4 ResNet-18 multi-task (the winner)

| Part | Detail |
|---|---|
| Backbone | ResNet-18 with ImageNet weights (`torchvision`), final layer removed → 512-number output ("style fingerprint") |
| Heads | dropout 0.2 → 5 linear layers (9, 31, 13, 9, 5 outputs) |
| Input | 128 × 128 photo, ImageNet colour normalisation |
| Loss | sum of the 5 cross-entropy losses, label smoothing 0.05 |
| Optimiser | AdamW, weight decay 1e-4, one-cycle learning-rate schedule (15% warm-up) |
| Learning rate | tuned: 3e-4 (val accuracy 0.702) vs **1e-3 (0.718)** at 2 epochs on half the data |
| Training | batch 128, up to 8 epochs, early stopping after 2 epochs without improvement; whole network fine-tuned |
| Augmentation | random horizontal flip, rotation ±10°, zoom 0.9–1.1, shift ±6%; **no colour changes** (colour is a target) |
| Hardware | Apple M4 GPU (MPS); 388 s |
| Outputs | tags for 61,964 products (`cnn_tags.parquet`) and their 512-number fingerprints (`cnn_embeddings.parquet`) |

### 5.5 Results

**Test macro-F1** (3,771 test photos; 1.0 = perfect):

| Model | Group | Type | Colour | Pattern | Who it's for | Train time |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.706 | 0.520 | 0.489 | 0.277 | 0.440 | 4 s |
| Decision Tree | 0.576 | 0.337 | 0.452 | 0.238 | 0.353 | 18 s |
| Random Forest | 0.780 | 0.486 | 0.438 | 0.219 | 0.392 | 24 s |
| Gradient Boosted Trees | 0.821 | 0.544 | 0.541 | 0.339 | 0.528 | 112 s |
| Small CNN (64 px) | 0.856 | 0.612 | 0.532 | 0.353 | 0.529 | 294 s |
| **ResNet-18 multi-task (128 px)** | **0.916** | **0.743** | **0.600** | **0.524** | **0.687** | 388 s |

**ResNet-18 in full** (test photos, then new products launched from Aug 26):

| Target | Accuracy (test) | Macro-F1 (test) | ROC-AUC (test) | Accuracy (new products) |
|---|---|---|---|---|
| Product group | 91.8% | 0.916 | 0.994 | 92.3% |
| Product type | 81.7% | 0.743 | 0.988 | 75.5% |
| Colour | 72.1% | 0.600 | 0.954 | 73.2% |
| Pattern | 70.9% | 0.524 | 0.910 | 69.8% |
| Who it's for | 79.4% | 0.687 | 0.930 | 74.0% |

**Accuracy on the 3,364 new products, all models:**

| Model | Group | Type | Colour | Pattern | Who it's for |
|---|---|---|---|---|---|
| Logistic Regression | 78.0% | 56.7% | 66.9% | 52.9% | 57.9% |
| Decision Tree | 65.8% | 43.9% | 63.8% | 47.5% | 49.5% |
| Random Forest | 83.6% | 55.9% | 67.6% | 57.8% | 65.9% |
| Gradient Boosted Trees | 86.3% | 57.6% | 71.5% | 59.5% | 67.9% |
| Small CNN | 88.7% | 63.4% | 71.4% | 61.7% | 66.9% |
| **ResNet-18** | **92.3%** | **75.5%** | **73.2%** | **69.8%** | **74.0%** |

**Where ResNet-18 fails** (recall per class, test photos):

| Class | Recall | Usually confused with |
|---|---|---|
| Type "Top" | 5% | blouse, T-shirt, sweater |
| Pattern "Lace" | 21% | solid (fine texture lost at 128 px) |
| Colour "Dark Grey" | 23% | black, grey |
| Pattern "Melange" | 23% | solid |
| Colour "Light Beige" / "Beige" | 32% / 36% | each other, white |
| Who it's for "Divided" (teen line) | 37% | Ladieswear |

**Conclusions:**
- **Pretraining wins.** ResNet-18 starts from a network that already knows shapes and textures. It beats every model on every target; the biggest gains are pattern and audience.
- **It generalises to new products.** Accuracy on never-seen launches is within 0–7 points of the regular test.
- **The trade-off.** Logistic Regression gets 77% of ResNet's product-group F1 in 1% of the training time.
- **Charts:** `A_model_comparison.png`, `A_sample_predictions.png`, `A_learning_curves.png`, `A_cm_resnet_*.png` (confusion matrices). **Tables:** `A_image_results.csv`, `A_image_f1_table.csv`, `A_resnet_per_class_recall.csv`, `A_classic_tuning.csv`, `A_nn_tuning.csv`.

---

## 6. What the photo fingerprint knows (`06` and `07`)

The ResNet-18 was trained on 5 labels only. Its 512-number fingerprint turned out to hold much more.

**Method: linear probes.**
- A ridge regression (a straight-line model) is fitted from the 512 numbers to each new target.
- A straight line cannot invent knowledge, so a high score means the detail is already in the fingerprint.
- **Fair scoring:**
  - 5-fold cross-validation, grouped by design (`product_code`), so colour versions of a design never sit on both sides
  - scored only on the **40,599 products the network never saw**
  - the ridge strength is chosen on the products the network did see
- **Compared against:** the network's 5 output tags, and H&M's structured catalog labels (type, group, colour, pattern, audience) as one-hot inputs.

### 6.1 First pass: 32 targets (`06_embedding_deep_dive.py`)

| Target | Photo AUC | Catalog labels AUC |
|---|---|---|
| Denim | 0.985 | 0.990 |
| Hood | 0.978 | 0.968 |
| Bright vs muted colour | 0.960 | |
| High waist | 0.958 | |
| Collar | 0.956 | |
| Sleeveless / short sleeves | 0.945 / 0.944 | 0.872 / 0.860 |
| Knitted | 0.933 | |
| Wool | 0.918 | |
| Lace | 0.913 | |
| Zip | 0.896 | |
| Slim / fitted | 0.881 | |
| Sells mainly in summer vs winter | 0.870 | |
| Smart/tailored vs casual/street | 0.825 | |
| Loose / oversized fit | 0.825 | |
| Premium vs budget price within type | 0.773 | |
| Launch becomes a top-20% seller of its type | 0.718 | |
| Fashion-forward vs everyday basics | 0.695 | |

- **Photo vs labels:** the photo alone beats catalog labels on 20 of 32 targets. Adding the photo to the labels improves all 32 (95% CIs above zero).
- **Price within type:** Spearman 0.42 from the photo, 0.43 from labels, 0.54 from both.
- **Fine jacket-like types** (the network only knew "Sweater" and "Jacket"): the six are told apart 80% of the time, against 46% for guessing.
- **Customers repeat details:** the top 10% of buyers of a detail are 1.3–2.3× as likely as average to buy it again next week, with details read from photos alone. Examples: lace 2.3×, hood 1.9×, denim 1.9×.

### 6.2 The attribute bank: everything, for every product (`07_attribute_bank.py`)

**93 details** from the written descriptions, matched by keyword. A detail is kept if at least 300 products (0.5%) have it.

| Family | Details | Median photo AUC | Median catalog AUC | Photo wins |
|---|---|---|---|---|
| Neckline & collar | 8 | **0.958** | 0.905 | 8 of 8 |
| Length | 6 | 0.929 | 0.917 | 5 of 6 |
| Fit & shape | 15 | 0.928 | 0.895 | 13 of 15 |
| Warmth | 2 | 0.921 | 0.940 | 0 of 2 |
| Sleeves & straps | 9 | 0.916 | 0.872 | 9 of 9 |
| Closures | 9 | 0.895 | 0.882 | 5 of 9 |
| Fabric & texture | 28 | 0.892 | 0.898 | 9 of 28 |
| Details | 16 | 0.892 | 0.892 | 10 of 16 |
| **All 93** | 93 | **0.912** | 0.894 | **59 of 93** |

- **Best:** underwired 0.997, denim 0.985, lapels 0.983, padded cups 0.982, hood 0.978, skinny 0.970, midi length 0.965, faux fur 0.965, shoulder straps 0.964, turtle neck 0.962, off-the-shoulder 0.960.
- **Weakest:** recycled material 0.746, wide 0.782, glossy 0.783, slit 0.790, velvet 0.797.
- **Adding the photo to the labels** helps 88 of 93. The biggest gains are short sleeves +0.089, off-the-shoulder +0.083 and sleeveless +0.082. Every detail's photo AUC has a 95% CI above 0.5.

**61 product types** (every type with ≥ 100 photos; 31 were never among the network's trained classes):

| Measure | Result |
|---|---|
| Top-1 accuracy | 70.6% (plain argmax 73.6%, but that ignores rare types) |
| Top-3 accuracy | 90.1% |
| Average recall per type | 70.4% |
| Guessing the largest type | 12.2% |
| Types never trained: median recall / median AUC | 71% / 0.98 |
| Examples | sunglasses 95%, blazer 87%, coat 77%, polo shirt 82%, hoodie 71%, cardigan 62% |

For the type decision, each type's score is rescaled using statistics from the seen products only. A plain argmax swamps rare types: it got coats 0%, although the coat AUC is 0.987.

**Continuous measures** (from sales before Aug 26):

| Measure | Photo | Catalog labels | Both |
|---|---|---|---|
| Season (summer share − winter share) | 0.50 | 0.45 | 0.53 |
| Price level within type | 0.41 | 0.43 | 0.53 |
| Launch strength within type (first 4 weeks) | 0.49 | 0.64 | 0.66 |

(Spearman rank correlation.)

**Output:** `attr_bank.parquet` holds out-of-fold photo scores for all 61,964 products (93 details, season, price level, launch strength, type), plus the true values for comparison. These feed the complete recommender.

**Not testable:**
- size: there is no size data
- "varsity": only 4 products mention it
- "muffler" and "overcoat" are filed by H&M under scarf and coat

**Charts:** `F_probe_auc.png`, `F_fine_types.png`, `F_taste_lift.png`, `G_attribute_families.png`, `G_fine_types.png`. **Tables:** `F_*.csv`, `G_attribute_probe.csv`, `G_attribute_families.csv`, `G_fine_types.csv`, `G_fine_types_summary.csv`, `G_continuous.csv`.

---

## 7. Basket analysis (`03_basket_analysis.py`)

**Basket:** everything one customer bought on one day. Window Jun 2 – Aug 25, 2020: 1.17 M baskets.

**Measures:**
- support(A) = share of baskets containing A
- confidence(A → B) = share of A's baskets that also contain B
- lift = confidence ÷ support(B). Lift above 1 means bought together more often than chance.

**Rules were mined at three levels.** Pairs are counted exactly with a sparse basket × attribute matrix; no sampling.
- product group: 100 rules (≥ 500 baskets together)
- product type: 2,102 rules (≥ 200)
- type | colour | pattern: 17,436 rules (≥ 100)

**Top product-type rules:**

| Rule | Confidence | Lift |
|---|---|---|
| Bikini top → swimwear bottom | 74% | 7.3 |
| Earring → necklace | | 9.9 |
| Heeled sandals → sandals | | 6.3 |
| Polo shirt → shirt | | 3.9 |
| Bra → underwear bottom | | 3.8 |
| Cardigan → sweater | | 3.2 |

**How it is used:**
- The recommender adds best-sellers of types linked to the customer's recent types (as candidates), plus the best rule lift (as a feature).
- These rules show co-occurrence, not cause and effect. For example, bikini tops and bottoms are sold as sets.

**Outputs:** `B_rules_group.csv`, `B_rules_type.csv`, `B_rules_combo.csv`, `B_top_rules.png`.

---

## 8. Recommender v1: purchase history (`04_recommender_models.py`)

### 8.1 Framing

For each customer and target week, recommend 12 products. Scoring all 105,542 products for every customer is too costly, so we use **two stages**:
1. **Candidate generation:** a short list of about 42 plausible products per customer.
2. **Ranking:** a model predicts "will this customer buy this item this week?" for every candidate. The top 12 scores are the recommendations.

### 8.2 Candidates (four sources)

| Source | Rule | Data |
|---|---|---|
| Repurchase | up to 12 items the customer bought in the last 4 weeks | history |
| Popular | last week's 24 best-sellers | history |
| Basket rules | best-sellers of the 3 types most linked (lift ≥ 1.5, confidence ≥ 3%) to the customer's recent types, up to 8 | history + catalog |
| **Photo look-alikes** | 12 items sold last week whose **photo fingerprint** is closest to the customer's average fingerprint | **photos (ResNet-18)** |

### 8.3 Features (43 per customer–product pair)

| Group | Features |
|---|---|
| Candidate source flags (4) | proposed by repurchase / popular / rules / photo look-alike |
| Item (5) | price (last 4 weeks), sales last week, sales last 4 weeks, sales trend, days since launch |
| Item catalog labels (6) | product type, group, colour, pattern, audience, garment group (as categories) |
| Customer behaviour (7) | days since last purchase, purchases (12 weeks), shopping days, spend, average price, online share, distinct types |
| Customer category mix (5) | share of purchases in Ladieswear / Baby & Children / Menswear / Sport / Divided |
| Customer table (6) | favourite group, age, club status, news frequency, FN flag, Active flag |
| Customer × item history (2) | times bought this item, days since last bought it |
| Customer × item match (5) | customer's share of purchases with this item's type / colour / pattern / audience / group |
| Basket (1) | highest rule lift from the customer's recent types to this item's type |
| **Photo (1)** | **cosine similarity between the item's fingerprint and the customer's average fingerprint** |
| Price (1) | item price ÷ customer's usual price |

### 8.4 Training data
- **Weeks:** training weeks Aug 26 – Sep 1 (58,517 customers, 2.47 M pairs) and Sep 2 – 8 (55,143 customers, 2.31 M pairs), all customers with history.
- **Validation:** Sep 9 – 15 (20,000 customers, 0.84 M pairs).
- **Test:** Sep 16 – 22 (all 49,219 customers with history, 2.07 M pairs).
- **Imbalance:** only 0.5% of pairs are purchases. Non-purchases are sampled down to 4 per purchase (118,405 training pairs, 20% purchases), and models use class weights.
- **Candidate coverage:** the candidates contain 7.6% of test-week purchases. This caps what any ranker can find.

### 8.5 Models and tuning (all picked by validation MAP@12)

| Model | Settings tried | Picked | Val MAP@12 |
|---|---|---|---|
| Logistic Regression | C ∈ {0.01, 0.1, 1}; class-balanced | C = 1 | 0.0309 |
| Decision Tree | depth {6, 10, 14} × min leaf {100, 500} | depth 10, leaf 100 | 0.0321 |
| Random Forest | 3 configurations | 300 trees, depth 18, leaf 50, √features | 0.0347 |
| **Gradient Boosted Trees (LightGBM)** | lr {0.05, 0.1} × leaves {15, 31, 63} × categorical handling {on, off}; up to 1,000 trees, early stopping on validation AUC | **lr 0.05, 63 leaves, categorical on** | **0.0357** |
| Neural network (PyTorch MLP) | 5 configurations: Adam/SGD, lr, batch, layers, dropout | SGD (momentum 0.9) lr 0.05, batch 4096, layers 256-128-64, dropout 0.1 | 0.0327 |

**MLP details:**
- Inputs: standardised numeric features plus one-hot small categories.
- Body: Linear → BatchNorm → ReLU → Dropout per layer.
- Loss: binary cross-entropy with positive-class weighting.
- Training: up to 15 epochs, early stopping on validation AUC.

**A bug we fixed:** LightGBM's default early stopping watched log-loss, which stopped training after about 1 tree on unbalanced data. Watching AUC instead fixed it: GBT went from worst (0.0286) to best (0.0368).

### 8.6 Results (test week, 49,219 customers with history)

| Model | MAP@12 | Hit@12 | Pair ROC-AUC | Pair F1 at 0.5 | Train time |
|---|---|---|---|---|---|
| Baseline: last week's best-sellers | 0.0092 | 6.5% | – | – | – |
| Logistic Regression | 0.0321 | 12.6% | 0.781 | 0.022 | 0.1 s |
| Decision Tree | 0.0321 | 12.3% | 0.769 | 0.023 | 0.9 s |
| Random Forest | 0.0364 | 13.2% | 0.800 | 0.039 | 5.8 s |
| **Gradient Boosted Trees** | **0.0368** | **13.3%** | **0.807** | 0.035 | 11.1 s |
| Neural network (MLP) | 0.0337 | 13.1% | 0.797 | 0.027 | 4.0 s |

Including the 19,765 buyers with no recent history (who get best-sellers), MAP@12 over all buyers is 0.0285 vs 0.0087.

**Paired bootstrap, GBT minus each other model:**

| Comparison | MAP@12 difference | 95% CI |
|---|---|---|
| vs best-sellers | +0.0276 | 0.0263 to 0.0290 |
| vs Random Forest | +0.0004 | −0.0001 to 0.0008 (tie) |
| vs MLP | +0.0031 | 0.0025 to 0.0036 |
| vs Logistic Regression | +0.0046 | 0.0040 to 0.0053 |
| vs GBT without photo features | +0.0005 | 0.0001 to 0.0009 |
| vs GBT without any photo input (no features, no look-alikes) | **+0.0013 (3.5%)** | 0.0008 to 0.0017 |

**Pair-level confusion matrix** (GBT, threshold 0.5, 2.07 M test pairs):

| | Predicted no | Predicted yes |
|---|---|---|
| **Not bought** | 1,674,867 | 385,856 |
| **Bought** | 4,407 | 7,166 |

It finds 62% of purchases, but only 1.8% of its "yes" answers are right. With 0.56% positives, a yes/no threshold is the wrong lens; ranking (MAP@12) is how the model is used.

**Top features** (share of GBT gain):
1. days since the customer last bought the item, 20%
2. sales last week, 13%
3. bought it in the last 4 weeks, 7%
4. product type, 4.5%
5. sales last 4 weeks, 4.3%
6. times bought, 4.1%
7. age, 3.3%
8. **photo similarity, 3.2%**
9. recency, 3.2%
10. sales trend, 3.1%

**Candidate sources** (share of purchases found by each; sources overlap):

| Source | Purchases found |
|---|---|
| popular | 52% |
| repurchase | 41% |
| **photo look-alikes** | **13%** |
| rules | 6% |

**Charts:** `B_map12.png`, `B_feature_importance.png`, `B_cm_best.png`, `B_top_rules.png`. **Tables:** `B_rec_results.csv`, `B_rec_tuning.csv`, `B_rec_bootstrap.csv`, `B_confusion_matrices.csv`, `B_feature_importance.csv`, `B_candidate_sources.csv`.

---

## 9. Brand-new products (cold start) (`05_cold_start_bridge.py`)

### 9.1 Question
New products have no sales, so popularity and repurchase features are empty. **Can photo tags replace missing catalog labels, and does photo similarity help?**

### 9.2 Setup

| | |
|---|---|
| New product | first sold during the target week (stand-in for H&M's launch calendar) |
| Weeks | train 794 + 1,020 launches; validation 913; **test 667 launches, 4,346 customers who bought one** |
| Task | for each customer who bought a launch, rank **all** launches of the week; score the top 12 |
| Customer side | always true labels of their past purchases (those products are in the catalog) |
| Product side | version A: true catalog labels · B: **CNN photo tags** · C: CNN tags + **photo similarity** · D: catalog labels + photo similarity · E: photo similarity alone |
| Features | for each of the 5 attributes, the share of the customer's past purchases with the product's value (log); plus photo similarity |
| Training pairs | each customer's purchased launches vs 40 random launches they did not buy |
| Models | Logistic Regression (C = 0.01, 1), Gradient Boosted Trees (300 trees); picked per version on validation |
| References | rule "sum of log shares" with labels or with tags (no training); random order |

### 9.3 Results

| Ranking uses | Model (picked on validation) | Val MAP@12 | **Test MAP@12** | Test Hit@12 |
|---|---|---|---|---|
| A: catalog labels | GBT | 0.0128 | 0.0112 | 5.1% |
| B: CNN photo tags | GBT | 0.0143 | 0.0130 | 6.0% |
| C: photo tags + photo similarity | Logistic Regression | 0.0179 | 0.0220 | 8.1% |
| D: catalog labels + photo similarity | GBT | 0.0196 | 0.0186 | 7.2% |
| **E: photo similarity only** | none | 0.0171 | **0.0232** | **8.4%** |
| Rule, catalog labels | none | 0.0133 | 0.0162 | 7.0% |
| Rule, CNN tags | none | 0.0131 | 0.0142 | 6.9% |
| Random order | none | 0.0040 | 0.0055 | 2.4% |

**Paired bootstrap:**

| Comparison | Validation | Test |
|---|---|---|
| Photo tags instead of labels (trained) | +0.0015 (−0.0008 to 0.0040), not clear | +0.0019 (−0.0005 to 0.0042), not clear |
| Adding photo similarity to tags | **+25%** (CI excludes 0) | **+68%** (CI excludes 0) |
| Adding photo similarity to labels | **+53%** (CI excludes 0) | **+67%** (CI excludes 0) |
| Photo tags vs random | +256% | +136% |

**CNN tag accuracy on the test week's launches** (majority-class guess in brackets):
- group 92% (39%)
- type 76% (19%)
- colour 76% (31%)
- pattern 71% (54%)
- who it's for 70% (38%)

**Findings:**
- **Photo tags can replace catalog labels.** There is no clear difference either way.
- **"Looks like what you bought before" is the strongest single signal** for new products, clear in both weeks.
- **It is broader style matching, not repeat buying.** Only 1.6% of launch purchases were the same design the customer had bought before.
- **A design lesson.** The first models also saw the product's category directly. They learned which kinds of launches sold well in the training weeks, which did not carry over, so they ranked barely above random. Using only "how well does it match this customer" features fixed it.
- **At-risk customers** (bottom third of predicted return; 580 people) get equally good launch recommendations: version C scores 0.022 in both groups.

**Charts:** `C_cold_start_map.png`, `C_tag_accuracy_new.png`. **Tables:** `C_cold_start_results.csv`, `C_cold_start_comparisons.csv`, `C_cold_start_tuning.csv`, `C_cnn_tag_accuracy_new_products.csv`, `C_at_risk_map.csv`.

---

## 10. The complete recommender system (`08_full_recommender.py`)

### 10.1 Architecture

```mermaid
flowchart TB
    PH["Product photos"] --> CNN["ResNet-18 multi-task CNN"]
    CNN --> TAG["5 tags per product"]
    CNN --> FP["Style fingerprint, 512 numbers"]
    FP --> BANK["Attribute bank: 93 details, 61 types, season, price level"]
    CT["Customer table: age, club, news"] --> CH["Churn model: who is likely to lapse"]
    TX["Transactions: last 12 weeks"] --> CH
    TX --> CAND["Candidates: about 55 per customer"]
    CT --> CAND
    FP --> CAND
    CL["Catalog labels and descriptions"] --> CAND
    CAND --> RANK["LightGBM ranker, 63 features"]
    BANK --> RANK
    CH --> RANK
    RANK --> TOP["Top 12 for each returning customer"]
    CL --> SLOT["Optional: reserve 0 to 3 slots for new launches"]
    FP --> SLOT
    SLOT --> TOP
    CT --> SEG["Best-sellers of the customer's segment"]
    SEG --> NEWC["Top 12 for each new or lapsed customer"]
    CH --> WHO["Who to contact in a retention campaign"]
```

### 10.2 The tabular churn model

| | |
|---|---|
| Population | customers with at least one purchase in the 12 weeks before the snapshot |
| Features (12) | days since last purchase, purchases, shopping days, visits in the last 28 days, days since first seen (in window), spend, average price, online share, age, club status, news frequency, FN, Active |
| Label | **lapsed = no purchase in the next 28 days** |
| Training | snapshot **Jul 22**, label window Jul 22 – Aug 18 (before every target week); 80% of customers |
| Model | LightGBM, 300 trees, lr 0.05, 31 leaves, min 200 per leaf, row/column sampling 0.8 |

| Check | Customers | Lapse rate | ROC-AUC | Lapse rate in the riskiest 10% |
|---|---|---|---|---|
| Held-out 20%, Jul 22 | 102,023 | 68.3% | **0.697** | 88.9% |
| Aug 19 snapshot, not refit (out of time) | 523,673 | 69.2% | **0.691** | 87.4% |

**Uses:**
1. **Who to contact:** rank customers by risk.
2. **A ranker feature** (`churn_risk`): no measurable effect there.
3. **Analysis:** do recommendations work for at-risk customers?

### 10.3 Candidates (about 55 per returning customer)

| Source | Rule | Data |
|---|---|---|
| Repurchase | up to 12 items bought in the last 4 weeks | history |
| Popular | last week's 24 best-sellers | history |
| Basket rules | up to 8 items via linked types | history + catalog |
| Photo look-alikes | 12 closest fingerprints among items sold last week | **photos** |
| **Age-band best-sellers** | last week's top 12 among customers of the same age band (unknown, <25, 25–34, 35–44, 45–54, 55+) | **customer table** + history |
| **Launches by photo** | 6 of this week's new launches closest to the customer's fingerprint | **photos** |
| **Launches by catalog** | 6 launches with the best catalog-label match (sum of log shares over type, colour, pattern, audience, group) | catalog |

**Coverage** (test week): candidates contain 8.1% of purchases and 5.8% of launch purchases.

### 10.4 Features (63)

| Block | Count | Features |
|---|---|---|
| Recommender v1 (section 8.3) | 43 | history, catalog, customer table, photo similarity |
| New candidate flags | 4 | proposed by age-band best-sellers / launch-by-photo / launch-by-catalog; is a new launch |
| Customer table | 2 | churn risk at the start of the week; the item's share (per mille) of the customer's age band's purchases last week |
| **Photo attribute taste** | 13 | match between the customer's average photo-read details (relative to the average purchase) and the item's details: overall + 8 families; item season; season gap to the customer; item price level; price-level gap |
| **Photo type** | 1 | share of the customer's purchases with the item's photo-read product type |

**Launches have no sales history:** popularity 0, item age 0 (the launch day inside the week is not used), price unknown. Their photo-read price level and season are known.

### 10.5 Training and tuning
- **Training data:**
  - training weeks: 50,000 returning customers sampled per week, all purchases plus 4 sampled non-purchases each (111,470 pairs)
  - validation: 20,000 customers
  - test: all 49,219 returning customers (2.69 M pairs)
- **Model:** LightGBM ranker-as-classifier, class weights, early stopping on validation AUC (metric fixed to AUC).
- **Grid:**

  | Setting | Trees | Val MAP@12 |
  |---|---|---|
  | lr 0.05, 63 leaves, categorical | 287 | 0.0353 |
  | **lr 0.05, 31 leaves, categorical (picked)** | 300 | **0.0355** |
  | lr 0.05, 63 leaves, numeric codes | 164 | 0.0354 |

### 10.6 New or lapsed customers

19,765 test-week buyers had no purchases in the previous 12 weeks. They get last week's best-sellers within their customer segment, filled from the overall list. The segmentation was picked on the validation week:

| Segmentation | Val MAP@12 | Test MAP@12 |
|---|---|---|
| one list for everyone | 0.0072 | 0.0077 |
| age band | 0.0084 | 0.0087 |
| **age band × fashion-news flag** (picked) | 0.0084 | **0.0089** |
| age band × club status | 0.0083 | 0.0086 |

### 10.7 Results (test week, all 68,984 buyers)

| System | MAP@12 all buyers | MAP@12 returning (49,219) | Hit@12 returning | MAP@12 new/lapsed (19,765) |
|---|---|---|---|---|
| Last week's best-sellers | 0.0087 | 0.0092 | 6.5% | 0.0077 |
| Recommender v1 (retrained on the same sample) | 0.0282 | 0.0364 | 13.2% | 0.0077 |
| **Complete system** | **0.0287** | **0.0367** | **13.6%** | **0.0089** |

**Paired bootstrap (resampling customers):**
- **Complete vs best-sellers:** +0.0200 for all buyers (CI 0.0191 to 0.0211).
- **Complete vs v1:**
  - all buyers: +0.0006 (CI 0.0002 to 0.0009), clear, mainly from the segment lists for new customers
  - returning customers only: +0.0003 (CI −0.0002 to 0.0007), not clear

### 10.8 What each input is worth (remove it, retrain, compare)

Returning customers, change in MAP@12 vs the complete system:

| Input removed | Change | 95% CI | Verdict |
|---|---|---|---|
| **Customer table** (age, club, news, churn risk, age-band best-sellers) | **−2.3%** | −3.2% to −1.1% | clearly helps |
| **Photo style fingerprint** (look-alikes + similarity) | **−1.9%** | −3.1% to −0.7% | clearly helps |
| All photo input | −1.2% | −2.5% to +0.1% | borderline |
| Churn-risk score | −0.4% | −1.3% to +0.6% | no effect |
| Photo attribute taste (attribute bank) | +0.8% | −0.2% to +1.8% | no effect |
| Photo details swapped for description details | +0.9% | −0.3% to +2.0% | no effect |
| New-launch candidates | +0.8% | −0.2% to +2.0% | no effect on MAP |

**Where the ranking signal comes from** (share of LightGBM gain):

| Family | Share | Top features |
|---|---|---|
| Purchase history | 52.3% | days since last bought the item 29.7%, sales last week 7.9%, trend 2.4% |
| Customer table | 21.0% | item's share of the age band's purchases 18.5%, age 1.3% |
| Catalog labels | 14.0% | product type 3.8%, garment group 2.1%, audience share 1.9% |
| Product photos | 12.7% | photo similarity 1.8%, attribute matches |

**Why the 93 photo details do not help this ranker,** even though customers repeat them: for a returning customer, history and catalog shares already hold those habits. The details matter where history is missing.

### 10.9 Customers at risk of lapsing

| Churn-risk quartile (test-week buyers) | Customers | Best-sellers | Recommender v1 | Complete system |
|---|---|---|---|---|
| Q1 lowest risk | 12,305 | 0.0109 | 0.0417 | 0.0426 |
| Q2 | 12,305 | 0.0088 | 0.0346 | 0.0343 |
| Q3 | 12,304 | 0.0084 | 0.0356 | 0.0356 |
| **Q4 highest risk** | 12,305 | 0.0086 | 0.0337 | **0.0343 (4.0×)** |

The recommender works as well for the riskiest customers as for everyone. The churn model can pick *who* to contact; the recommender picks *what* to show.

### 10.10 Reserved slots for new launches

**The problem.** Given launch candidates, the ranker put a launch in only 0.15% of slots: products with no sales rarely beat proven sellers.

**The fix.** Reserve the last 1–3 of the 12 slots for launches. Five rules for filling them were compared, and the rule was picked on the validation week.

| Rule (2 reserved slots, test week) | Launch buyers (4,346) shown a launch they bought | MAP@12 change |
|---|---|---|
| **Written-description detail match (93 details)** | **2.9%** | −1.0% |
| Photo similarity (fingerprint) | 2.1% | −1.1% |
| Complete-system score | 2.0% | −1.1% |
| Photo-read detail match | 1.9% | −1.1% |
| Catalog-label match | 1.6% | −1.1% |
| No reserved slots | 0.1% | 0 |

**Paired bootstrap (percentage points of launch buyers, 2 slots):**

| Comparison | Validation (2,380 launch buyers) | Test (4,346) |
|---|---|---|
| Description details − catalog labels | +0.4 (−0.2 to 1.1) | **+1.3 (0.8 to 1.8)** |
| Photo similarity − catalog labels | −0.2 (−0.8 to 0.4) | +0.5 (0.0 to 1.0) |
| Photo-read details − catalog labels | −0.3 (−0.9 to 0.3) | +0.3 (−0.3 to 0.8) |
| Description details − photo similarity | **+0.6 (0.0 to 1.2)** | **+0.8 (0.3 to 1.4)** |

With 3 slots, description details reach 3.9% of launch buyers for a 1.7% MAP@12 cost.

**Charts:** `H_system_map.png`, `H_ablation.png`, `H_input_importance.png`, `H_at_risk.png`, `H_launch_slots.png`. **Tables:** `H_system_results.csv`, `H_bootstrap.csv`, `H_churn_model.csv`, `H_cold_segments.csv`, `H_candidates.csv`, `H_tuning.csv`, `H_feature_importance.csv`, `H_input_importance.csv`, `H_at_risk.csv`, `H_launch_slots.csv`, `H_launch_slot_bootstrap.csv`.

---

## 11. Where the image model matters, stage by stage

The ResNet-18 produces three things:
1. **Tags:** group, type, colour, pattern, who it's for.
2. **The style fingerprint:** 512 numbers.
3. **The attribute bank:** 93 details, 61 types, season and price level, read from the fingerprint.

Every place they are used, and what they were worth:

| Stage | What the image model supplies | Measured value | Verdict |
|---|---|---|---|
| Product tagging (02) | 5 tags for any photo, including launches | macro-F1 0.92 / 0.74 / 0.60 / 0.52 / 0.69; new-product accuracy 92% / 76% / 73% / 70% / 74% | strong; beats all 5 alternatives |
| Hidden knowledge (06, 07) | 93 details, 61 types, season, price level | median AUC 0.91; types 71%; photo beats catalog labels on 59 of 93 | strong, and often finer than the catalog |
| Recommender v1 candidates (04) | photo look-alikes | find 13% of the purchases the candidates contain | useful |
| Recommender v1 features (04) | photo similarity | all photo input +0.0013 MAP@12 (3.5%, CI 0.0008–0.0017) | small but real |
| New products (05) | tags instead of catalog labels | no clear difference (photo tags +0.0019, CI −0.0005 to 0.0042) | **can replace labels** |
| New products (05) | photo similarity | +25% to +68% MAP@12 over tags or labels, both weeks | **strongest link** |
| Complete system ranker (08) | look-alikes + similarity | +1.9% MAP@12 (CI 0.7–3.1%) | clearly helps |
| Complete system ranker (08) | 93 details, season, price, type | no measurable change | redundant with history |
| Launch slots (08) | photo similarity | 2.1% of launch buyers vs 1.6% for labels (clear in the test week only) | second-best rule after written descriptions |
| Churn (Link 1, earlier) | photo taste features | +0.0003 AUC | does not predict *who* returns |
| Sales forecast (Link 3, earlier) | photo of a new product | R² 0.614 → 0.629 (CI on gain 0.011–0.020) | modest, real |

**The pattern:**
- **The image model is strong at describing products.**
- **It matters most where there is no history:** brand-new products, and look-alike discovery.
- **It adds little** to predicting what a returning customer will buy again, or *who* will come back. History already holds that.

---

## 12. Evaluation metrics explained

| Metric | Where | Meaning in plain words | Formula / note |
|---|---|---|---|
| **Accuracy** | image models, pairs | share of predictions that are right | correct ÷ all |
| **Precision** | image models, pairs | of the items predicted "yes" (or class X), how many really are | TP ÷ (TP + FP); macro = average over classes |
| **Recall** | image models, pairs | of the real "yes" (or class X), how many were found | TP ÷ (TP + FN) |
| **F1** | image models, pairs | balance of precision and recall | 2PR ÷ (P + R); **macro-F1** averages over classes, so rare classes count equally |
| **ROC-AUC** | image models, churn, pairs, probes | chance a random positive is scored above a random negative; 0.5 = coin flip, 1 = perfect | multi-class: one-vs-rest, averaged |
| **Confusion matrix** | image models, pairs | table of actual vs predicted classes | `A_cm_resnet_*.png`, `B_cm_best.png` |
| **MAP@12** | recommenders | main metric. For each customer, average precision of their 12 recommendations, rewarding correct items placed early; then the mean over customers | AP@12 = (1 ÷ min(bought, 12)) × Σ over positions k of [precision at k × 1 if item k was bought] (Kaggle definition) |
| **Hit@12** | recommenders | share of customers who bought at least one of their 12 | simple and easy to explain |
| **Launch hit rate** | launch slots | of customers who bought a new launch, share shown one they bought | |
| **Spearman correlation** | price, season, forecasting | how well two rankings agree (−1 to 1) | |
| **R²** | Link 3 forecasting | share of variation in sales explained | |
| **Support / confidence / lift** | basket rules | how common, how reliable, how much above chance | section 7 |
| **95% bootstrap CI** | all comparisons | resample customers (or products) with replacement 1,000–2,000 times, recompute the difference; the middle 95% of results. **If it excludes 0, the difference is clear** | paired: both systems are scored on the same resampled customers |
| **Ablation** | 04, 08 | remove one input, retrain, measure the drop: what the input is worth | stronger evidence than feature importance |
| **Feature importance (gain)** | 04, 08 | how much each feature improves the trees' splits | shows reliance, not necessity |

**Why MAP@12 and not accuracy for recommendations.**
- Only about 0.5% of candidate pairs are purchases, so saying "no" to everything is 99.5% accurate and useless.
- What matters is whether the 12 items shown include what the person buys. MAP@12 is also the metric of the original Kaggle competition.

---

## 13. Preventing leakage and keeping the test fair

- **Time order:**
  - every feature, candidate and basket rule uses only data from **before** the week it predicts
  - the churn model is trained on Jul 22 with labels ending Aug 18, before every target week
- **One test week, used once:**
  - all models, settings, the segment choice and the launch-slot rule are picked on the **validation week**
  - the test week is never used for choices
- **New products are truly unseen:**
  - products first sold on or after Aug 26 never trained or tuned the image models
  - launch features never use sales or the launch day within the target week
- **Probes are out-of-fold:**
  - the attribute bank's scores for a product never use that product's own label
  - folds keep colour versions of a design together
  - scores are reported only on products the network never saw
  - season and price targets use sales before Aug 26 only
- **Paired comparisons:** every "A vs B" is scored on the same customers, with bootstrap CIs.
- **Negative findings are reported:** churn score, photo details in the ranker, the validation-week photo-vs-labels result.

---

## 14. Earlier work and how it connects

### The original project (proposal and first analyses)

**Churn dataset** (`build_datasets.py`): 737,783 customers who bought between Feb 23 and Aug 22, 2020 (a 26-week window).
- **Target:** `buys_again_30d`, whether they bought again Aug 23 – Sep 22. 73% did not.
- **Features:** recency, frequency, spend, online share, variety, category shares, age, club, news.

**Original churn models** (`code/tabular_analysis.py`):

| Model | Accuracy | F1 | AUC |
|---|---|---|---|
| Logistic Regression | 0.690 | 0.530 | 0.744 |
| Decision Tree | 0.671 | 0.520 | 0.732 |
| Random Forest | 0.695 | 0.528 | 0.743 |
| Gradient Boosted Trees | 0.689 | 0.527 | 0.744 |
| PyTorch MLP | 0.681 | 0.527 | 0.743 |

**Original image models** (`code/image_analysis.py`): up to 3,000 photos per product group, 64 × 64 px, label = product group.

| Model | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| Decision Tree | 0.590 | 0.589 | 0.857 |
| Random Forest | 0.804 | 0.800 | 0.970 |
| Gradient Boosted Trees | 0.832 | 0.827 | 0.978 |
| CNN (3 blocks, 32-64-128) | 0.860 | 0.856 | 0.986 |

### The three links (`code/link1–3`)

| Link | Question | Result | Where it shows up now |
|---|---|---|---|
| **Link 1** | Do photo-based taste features improve churn prediction? (737,783 customers, 5 models) | Barely: GBT AUC 0.7454 → 0.7457 (+0.0003, CI 0.00001–0.00065) | Confirmed: the churn model uses tabular data only; photos are used for *what*, not *who* |
| **Link 2** | Churn picks who, photos vs labels pick what (all products on sale) | Labels beat photos alone (hit@12 1.7% vs 1.2%); photos added to a history model: hit@12 +0.0001 (n.s.) | The who/what split became the system's architecture. With candidates plus a ranker, the photo fingerprint now adds a clear +1.9% |
| **Link 3** | Does a new product's photo predict its first-month sales? | R² 0.614 → 0.629 (+0.016, CI 0.011–0.020); clear in 2 of 3 periods | The attribute bank reads launch strength from the photo (Spearman 0.49); labels + photo 0.66 |

### The final project's parts
- **Part A (02):** the ResNet-18 replaced the 64 px CNN. The small CNN reproduces the original result (product-group F1 0.856 both times). ResNet-18 reaches 0.916 and adds 4 more targets.
- **Parts B–C (03–05):** recommender v1 and the new-product bridge, where photos proved strongest.
- **Parts D–E (06–07):** the fingerprint's hidden knowledge.
- **Part F (08):** everything in one system, with each part doing the job it proved good at.

---

## 15. Limits and next steps

**Limits:**
- **Offline evaluation, one test week.** Results come from September 2020, in a pandemic year with 66.5% online shopping, with one validation week and one test week. Hits show prediction, not cause; an A/B test would measure real uplift.
- **Candidates cap results.** About 55 candidates contain 8.1% of purchases (5.8% of launch purchases).
- **"New launch" = first sold that week.** This stands in for the launch calendar H&M knows in advance. It slightly favours launches, since each one sold at least once.
- **Sampling.** The complete system trains on 50,000 returning customers per week, to keep the run under 7 minutes.
- **The churn model sees only 12 weeks of history.** Its AUC is 0.70, against 0.744 for the original 26-week model.
- **Photos:** 128 px hides fine textures (lace, melange). Groups outside the 9 trained ones become "Other". 61,964 of 105,542 products are in our photo cache; the rest get no photo features.
- **Prices are scaled by Kaggle,** so only relative price is meaningful. There is no size data.
- **Associations, not causes:** basket rules, feature importance, and "customers repeat details".

**Next steps:**
- Higher-resolution photos for textures.
- More weeks and seasons, to check stability.
- A dedicated "new arrivals for you" list, ranked by description details and photo similarity.
- Use the churn model to target retention messages, and test them with a live A/B test.
- Broader candidate generation, since coverage is the ceiling.

---

## 16. How to reproduce

**Environment:**
- Python 3.14 (virtual environment `.venv`)
- `final_project/requirements.txt`: numpy, pandas, pyarrow, scipy, scikit-learn 1.9, lightgbm 4.7, torch 2.15, torchvision 0.29, matplotlib, pillow
- Tested on an Apple M4 (16 GB) with the GPU via MPS. Runs on CPU too, but `02` is slower.

**Data:** put `h-and-m-personalized-fashion-recommendations.zip` and `transactions_train.csv` in the repo root.

**Run from `final_project/`, in order:**

| # | Script | Does | Time |
|---|---|---|---|
| 1 | `01_data_prep.py` | compact tables, image dataset, 128 px photo cache, EDA charts | ~1.5 min |
| 2 | `02_image_models.py` | 4 classic models + small CNN + ResNet-18; tags and fingerprints | ~22 min |
| 3 | `03_basket_analysis.py` | association rules | ~10 s |
| 4 | `04_recommender_models.py` | recommender v1: 5 tuned models, ablations | ~3.5 min |
| 5 | `05_cold_start_bridge.py` | new products: labels vs tags vs photo similarity | ~1.5 min |
| 6 | `06_embedding_deep_dive.py` | 32 hidden details, price, fine types, taste lift | ~1.5 min |
| 7 | `07_attribute_bank.py` | 93 details, 61 types, season, price, launch strength | ~1 min |
| 8 | `08_full_recommender.py` | churn model, complete system, ablations, launch slots | ~6.5 min |

**Gotchas we hit and fixed:**
- On macOS, `lightgbm` must be imported **before** `torch`, and torch runs with 1 CPU thread when both are loaded. Two OpenMP runtimes otherwise crash or deadlock.
- python.org's Python on macOS has no web certificates. `02` points to `certifi` so the ResNet-18 weights can download.
- LightGBM early stopping must watch AUC, not the default log-loss (section 8.5).

---

## 17. File map

| Path | What |
|---|---|
| `final_project/common.py` | paths, time windows, metrics (`clf_metrics`, `apk`, `map_hit`), chart style, photo loading |
| `final_project/recsys.py` | shared recommender pieces: data loading, history, customer features, share/rule/cosine features, ranking evaluation |
| `final_project/01_…08_*.py` | the pipeline (section 16) |
| `final_project/requirements.txt` | package versions |
| `final_project/PROJECT_REPORT.md` | narrative report |
| `final_project/PROJECT_KUNDALI.md` | this complete record |
| `final_project/results/results_summary.md` | results summary with slide suggestions |
| `final_project/results/eda_*.png` | data understanding charts |
| `final_project/results/A_*` | image models (Part A) |
| `final_project/results/B_*` | basket rules and recommender v1 (Part B) |
| `final_project/results/C_*` | new products (Part C) |
| `final_project/results/F_*` | fingerprint deep dive (Part D) |
| `final_project/results/G_*` | attribute bank (Part E) |
| `final_project/results/H_*` | complete system (Part F) |
| `final_data/fp/` (not shared) | processed data: parquet tables, photo cache, ResNet-18 weights, tags, fingerprints, attribute bank |
| `code/`, `figures/` | original project and Links 1–3 |
| `IS675_Team8_Project_Explained.md`, `IS675_Team8_Project_Simple.md` | original project write-ups |

---

## 18. Glossary

| Term | Plain meaning |
|---|---|
| **CNN** | a neural network for images that learns its own visual features (edges → shapes → objects) |
| **ResNet-18** | a well-known 18-layer CNN; "pretrained" means it already learned from 1.2 M everyday photos (ImageNet) before we taught it fashion |
| **Multi-task** | one network predicting several labels at once, sharing what it learns |
| **Fine-tuning / transfer learning** | starting from a pretrained network and training it further on our photos |
| **Style fingerprint (embedding)** | the 512 numbers the network uses internally to describe a photo; similar products have similar numbers |
| **Linear probe** | a simple straight-line model on the fingerprint, used to test what the fingerprint already knows |
| **Candidate generation** | building a short list of plausible products before ranking |
| **Ranker** | a model that scores each candidate; the top 12 are recommended |
| **LightGBM / Gradient Boosted Trees** | many small decision trees added one after another, each fixing the previous ones' mistakes |
| **Churn / lapse** | a customer stops buying (here: no purchase in the next 28 days) |
| **Cold start** | recommending when there is no history: a new product or a new customer |
| **Ablation** | removing one input and re-testing, to see what it was worth |
| **Bootstrap confidence interval** | re-running the comparison on thousands of resampled customer sets to see how sure the result is |
| **Leakage** | accidentally letting a model see information from the future; we prevent it by strict time windows |
| **Macro average** | averaging a metric over classes so that rare classes count as much as common ones |
