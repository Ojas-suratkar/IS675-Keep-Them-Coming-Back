# Keep Them Coming Back: complete project report

**IS 675 · Team 8** · H&M Personalized Fashion Recommendations data (Kaggle, 2018–2020; academic, non-commercial use only)

## Summary

We built one recommender for H&M that uses three kinds of data:
- **purchase history:** what each customer bought, when and how often
- **the customer table (tabular data):** age, club status, fashion-news settings, and a churn-risk score
- **product photos (deep learning):** a ResNet-18 network that reads each product's type, colour, pattern, fit, fabric, season and price level from its photo

It gives 12 recommendations to every customer who shopped in the test week (Sep 16–22, 2020): 68,984 people. All numbers below are from that week. The system was trained and tuned only on earlier weeks.

| | Last week's best-sellers | Full system |
|---|---|---|
| MAP@12, all 68,984 buyers | 0.0087 | **0.0287** (3.3×) |
| MAP@12, 49,219 returning customers | 0.0092 | **0.0367** (4.0×) |
| Returning customers who bought at least one of their 12 | 6.5% | **13.6%** |
| MAP@12, 19,765 new or lapsed customers | 0.0077 | **0.0089** (+16%) |

**What each source contributes.** We removed one input at a time, retrained, and compared (paired bootstrap, 95% CI):
- **Purchase history is the backbone.** It carries 52% of the model's feature importance. The strongest signals are repeat buying and what sold last week.
- **The customer table adds 2.3%** to MAP@12 for returning customers (CI 1.1% to 3.2%). For new customers it raises MAP@12 by 16%: they get best-sellers for their age band and fashion-news setting instead of one list for everyone.
- **The photo style fingerprint adds 1.9%** (CI 0.7% to 3.1%). It finds look-alikes of what the customer bought before.
- **These add nothing measurable to the ranking:** the 93 photo-read details, the churn score, and adding new launches as ordinary candidates.
  - The churn score's job is choosing *who* to contact. On held-out customers it ranks who will lapse at AUC 0.70.
  - The ranker almost never puts a brand-new product in the top 12. Reserving 2 of the 12 slots for launches costs about 1% of MAP@12. The best rule for filling them shows 2.9% of launch buyers a launch they bought.

**How the photo and tabular parts relate.** They share one goal: getting customers to come back and buy. They do different jobs:
- tabular data says *who* is drifting away and *how much* they shop
- purchase history says *what* they buy again
- photos say *what a product is and looks like*, which matters most when there is no sales history

## Contents

1. [The goal and the data](#1-the-goal-and-the-data)
2. [What we built for photos](#2-what-we-built-for-photos)
3. [What we built for the tabular data](#3-what-we-built-for-the-tabular-data)
4. [How they link: the complete system](#4-how-they-link-the-complete-system)
5. [Common goal or different goals?](#5-common-goal-or-different-goals)
6. [How helpful and impactful is it?](#6-how-helpful-and-impactful-is-it)
7. [How this relates to our earlier work](#7-how-this-relates-to-our-earlier-work)
8. [Limits](#8-limits)
9. [How to reproduce](#9-how-to-reproduce)
10. [Suggested slides](#10-suggested-slides)

---

## 1. The goal and the data

H&M wants customers to keep coming back. Two things get in the way:
- some customers drift away
- the right product is hard to find among 105,542 products, with 400 to 1,000 new ones every week

The Kaggle data links every source through two keys: `customer_id` and `article_id`.

| File | What it holds | Size |
|---|---|---|
| `customers.csv` | age, club member status, fashion-news frequency, FN and Active flags | 1.37 M customers |
| `transactions_train.csv` | who bought which product, on which day, price, online or store | 31.8 M purchases, Sep 2018 – Sep 2020 |
| `articles.csv` | catalog labels (group, type, colour, pattern, who it is for) and a written description | 105,542 products |
| images | one photo per product | we used 61,964 products with photos |

**Time split.** No model sees anything from the week it predicts:

| Weeks (2020) | Used for |
|---|---|
| Aug 26 – Sep 1, Sep 2 – 8 | training |
| Sep 9 – 15 | validation: choosing settings and models |
| Sep 16 – 22 | test: every number in this report unless stated |

Features use the 12 weeks before each target week. The churn model is trained on an earlier snapshot (Jul 22). Basket rules use Jun 2 – Aug 25.

---

## 2. What we built for photos

### 2.1 The CNN: a multi-task ResNet-18 (`02_image_models.py`)

| Choice | What we did |
|---|---|
| Network | ResNet-18, pretrained on ImageNet, fine-tuned end to end |
| Input | product photo resized to 128 × 128 pixels |
| Outputs | five "heads" on one shared body, one per attribute: product group (9 classes), product type (top 30 + Other), colour (top 12 + Other), pattern (top 8 + Other), who it is for (5: Ladieswear, Menswear, Baby/Children, Divided (teen), Sport) |
| Loss | sum of the five cross-entropy losses (label smoothing 0.05) |
| Training | AdamW (learning rate 1e-3, chosen from 3e-4 and 1e-3 with short runs), weight decay 1e-4, one-cycle schedule, batch 128, up to 8 epochs with early stopping |
| Augmentation | flips, ±10° rotation, 0.9–1.1 scale, ±6% shift. No colour changes, because colour is a target |
| Data | 25,136 photos split 70/15/15. A further 3,364 products launched from Aug 26 were held out completely |
| Hardware and time | Apple M4 GPU (MPS), 388 s |

We compared it with simpler models, all tuned on the validation photos:
- a **small CNN** trained from scratch: 64 px, 4 convolution blocks, tuned optimiser and dropout
- **classic machine learning:** Logistic Regression, Decision Tree, Random Forest and Gradient Boosted Trees, trained on hand-made features (colour histograms, HOG edge features, a 16 × 16 thumbnail)

**Test macro-F1** (1.0 = perfect):

| Model | Group | Type | Colour | Pattern | Who it's for | Train time |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.71 | 0.52 | 0.49 | 0.28 | 0.44 | 4 s |
| Decision Tree | 0.58 | 0.34 | 0.45 | 0.24 | 0.35 | 18 s |
| Random Forest | 0.78 | 0.49 | 0.44 | 0.22 | 0.39 | 24 s |
| Gradient Boosted Trees | 0.82 | 0.54 | 0.54 | 0.34 | 0.53 | 112 s |
| Small CNN (from scratch) | 0.86 | 0.61 | 0.53 | 0.35 | 0.53 | 294 s |
| **ResNet-18 (pretrained)** | **0.92** | **0.74** | **0.60** | **0.52** | **0.69** | 388 s |

- **ResNet-18 wins on every attribute.** It starts from a network that already knows shapes and textures.
- **It tags brand-new products almost as well as old ones.** Accuracy on the 3,364 never-seen launches vs regular test photos: group 92% vs 92%, type 76% vs 82%, colour 73% vs 72%, pattern 70% vs 71%, who it's for 74% vs 79%.
- **Where it fails:**
  - "Top" (5% recall): confused with blouse, T-shirt and sweater
  - dark grey and beige: similar shades
  - lace and melange: fine textures at 128 px
  - the teen line "Divided" (37%): looks like Ladieswear

### 2.2 The style fingerprint

The layer just before the five heads holds **512 numbers per photo**. We call it the style fingerprint. Two products with similar fingerprints look alike. We saved it for all 61,964 products, including the new launches the network never saw.

The recommender compresses it to 128 numbers (PCA). A customer's "style" is the average fingerprint of what they bought. "Looks like what you buy" is the cosine similarity between that average and a product's fingerprint.

### 2.3 The attribute bank: everything else the photo reveals (`06`, `07`)

The network was trained on five labels only. To find out what else the fingerprint holds, we fitted **linear probes**: simple straight-line models (ridge regression) on the 512 numbers.
- A straight line cannot invent knowledge, so a high score means the detail is already in the fingerprint.
- Probes are scored only on the **40,599 products the network never saw**.
- All colour versions of a design stay in the same fold (5-fold, grouped by design).

| What the photo reveals | Measured how | Result |
|---|---|---|
| **93 product details** from H&M's written descriptions (fit, length, neckline, sleeves, closures, details, fabric, warmth) | AUC (0.5 = coin flip) | median **0.91**; 88 of 93 are at 0.80 or higher; lowest 0.75 (recycled material) |
| ... compared with H&M's catalog labels | AUC | photo alone beats the labels on **59 of 93**; adding the photo to the labels improves **88 of 93** |
| **61 product types** (31 of them the network was never trained to name) | accuracy | **71%** top-1, **90%** top-3 (largest type alone: 12%); never-trained types: median recall 71%, median AUC 0.98 |
| **Season** (summer share minus winter share of past sales) | Spearman | 0.50 (catalog labels 0.45; both 0.53) |
| **Price level** within the product type | Spearman | 0.41 (catalog labels 0.43; both 0.53) |
| **Launch strength** (first-4-week sales within the type) | Spearman | 0.49 (catalog labels 0.64; both 0.66) |

By family (median AUC from the photo; from catalog labels in brackets):
- Neckline and collar 0.96 (0.91)
- Length 0.93 (0.92)
- Fit and shape 0.93 (0.90)
- Warmth 0.92 (0.94)
- Sleeves and straps 0.92 (0.87)
- Closures 0.90 (0.88)
- Fabric and texture 0.89 (0.90)
- Details 0.89 (0.89)

Examples:
- underwired 0.997, denim 0.985, lapels 0.983, hood 0.978, skinny 0.970, midi length 0.965, off-the-shoulder 0.960
- fine types the network never learned: blazer 87%, coat 77%, hoodie 71%, cardigan 62% correctly named among 61 types

**Customers repeat these details** (`06`). The top 10% of buyers of a detail are 1.3 to 2.3 times as likely as the average customer to buy it again the next week, using photo-read details alone. Examples: lace 2.3×, hood 1.9×, denim 1.9×, loose fit 1.6×.

Every product gets out-of-fold photo scores for all 93 details, season, price level and type. These are stored in `final_data/fp/attr_bank.parquet` and used by the recommender. Charts: `G_attribute_families.png`, `G_fine_types.png`, `F_probe_auc.png`, `F_taste_lift.png`.

Not testable here:
- **Size:** the data has no size information.
- **"Varsity":** only 4 products mention it.
- **"Muffler" and "overcoat":** H&M files these under scarf and coat.

---

## 3. What we built for the tabular data

### 3.1 The customer table and a churn model (`08_full_recommender.py`)

**Features:** one row per customer, from the 12 weeks before the snapshot:
- recency, frequency, shopping days, visits in the last 28 days, days since first seen
- spend, average price, online share
- from `customers.csv`: age, club status, fashion-news frequency, FN and Active flags

**Label:** lapsed = no purchase in the next 28 days.

**Model:** LightGBM, trained on the Jul 22 snapshot (label window Jul 22 – Aug 18). That is before every target week, so nothing leaks into the recommender.

| Check | Customers | Lapse rate | ROC-AUC | Lapse rate among the 10% rated riskiest |
|---|---|---|---|---|
| held-out 20% of customers, Jul 22 | 102,023 | 68% | **0.70** | 89% |
| later snapshot Aug 19, model not refit | 523,673 | 69% | **0.69** | 87% |

The original project's churn model scored AUC 0.744. That model used a 31-day window and features from two years of history. This one sees only 12 weeks, which likely explains most of the gap. It holds its accuracy on a later month without refitting.

### 3.2 Purchase-history features (`03`, `04`)

These come from the transactions, summarised per customer and per customer–product pair:
- **repeat behaviour:** days since the customer last bought this item, times bought
- **popularity:** sales last week and last 4 weeks, trend, item age, price vs the customer's usual price
- **category habits:** the customer's share of past purchases in the item's type, colour, pattern, group and audience
- **basket rules:** product types bought together on the same day, mined from 1.17 M baskets. Example: bikini top → swimwear bottom, lift 7.3. These describe co-occurrence, not cause.

### 3.3 The customer table inside the recommender

- **Age-band best-sellers:** last week's top 12 among customers of the same age band. Used both as candidates and as a feature ("this item's share of my age band's purchases").
- **Customer columns:** age, club, news settings and the churn-risk score, as ranker features.
- **New or lapsed customers:** customers with no purchases in the last 12 weeks get the best-sellers of their segment. On the validation week we compared four segmentations; age band × fashion-news flag won.

| Segmentation | Validation MAP@12 | Test MAP@12 |
|---|---|---|
| one list for everyone | 0.0072 | 0.0077 |
| age band | 0.0084 | 0.0087 |
| **age band × fashion-news flag** (picked) | 0.0084 | **0.0089** |
| age band × club status | 0.0083 | 0.0086 |

---

## 4. How they link: the complete system

```mermaid
flowchart TB
    PH["Product photos"] --> CNN["ResNet-18 multi-task CNN (02)"]
    CNN --> TAG["5 tags per product"]
    CNN --> FP["Style fingerprint, 512 numbers"]
    FP --> BANK["Attribute bank (07): 93 details, 61 types, season, price level"]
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

**Step by step, for one target week:**

1. **Who is shopping?** Customers who bought in the last 12 weeks are *returning*. Everyone else is *new or lapsed*.
2. **Candidates** for each returning customer (about 55). Each source uses a different kind of data:

   | Source | Data used | Share of the candidates' purchases it proposes (Part B) |
   |---|---|---|
   | items bought in the last 4 weeks | history | 41% |
   | last week's 24 best-sellers | history | 52% |
   | basket-rule items | history + catalog | (overlaps) |
   | 12 photo look-alikes of their past purchases | **photos** | 13% |
   | 12 best-sellers of their age band | **customer table** | new |
   | 6 launches by photo similarity + 6 by catalog match | **photos** + catalog | new |

3. **Ranking.** A LightGBM model scores every candidate with 63 features:
   - 43 from Part B: history, catalog, customer columns, photo similarity
   - the churn-risk score and age-band popularity
   - 4 flags: proposed by age-band best-sellers, by photo launch match, by catalog launch match; is a new launch
   - 13 photo-attribute taste features: how well the item's 93 photo-read details, season and price level match the customer's past purchases
   - the photo-read product type match

   It was trained on two weeks, with 4 non-purchases sampled per purchase. Settings were tuned on the validation week: 31 leaves, learning rate 0.05, early stopping.
4. **Launch slots (optional business setting).** The last 0 to 3 of the 12 slots can be reserved for this week's new launches (section 6.5).
5. **New or lapsed customers** get the best-sellers of their age band × fashion-news segment.
6. **Who to contact.** The churn model ranks all customers by risk of lapsing. A retention campaign would contact the riskiest and show them their 12 recommendations.

**Which data answers which question:**

| Question | Answered by | Model |
|---|---|---|
| Who is likely to drift away? | customer table + history | churn model (LightGBM) |
| What will a returning customer buy? | history first, then customer table, catalog and photos | candidates + LightGBM ranker |
| What do we show someone we know nothing about? | customer table | segment best-sellers |
| What is this new product, and who will like it? | photos and descriptions | ResNet-18 tags, fingerprint, attribute bank |

---

## 5. Common goal or different goals?

**One shared goal, three different jobs.** The shared goal is the project title: keep customers coming back and buying. Each part serves it differently:

| Part | Its job | What it is good at | What it cannot do alone |
|---|---|---|---|
| **Tabular churn model** | *who*: which customers are drifting away | ranks lapse risk at AUC 0.70; the riskiest 10% lapse 89% of the time | it does not say what to offer (its score adds no ranking skill: +0.4%, CI −0.6% to +1.3%) |
| **Purchase history + customer table** | *what*, for customers we know | 4× best-sellers; the customer table alone adds 2.3% | it knows nothing about products with no sales |
| **Photo deep learning** | *what is this product*: tags, look-alikes, 93 details, season, price | reads products the day they launch; look-alikes add 1.9% | it does not know who is about to leave (photo taste adds ~0.0003 AUC to churn, Link 1) |

**The parts fit together; they do not compete:**
- **The recommender works just as well for customers at risk of lapsing.** This answers "can a retention campaign show them something useful?":

  | Churn-risk quartile (test-week buyers) | Customers | Best-sellers | Part B | Full system |
  |---|---|---|---|---|
  | Q1 lowest risk | 12,305 | 0.0109 | 0.0417 | 0.0426 |
  | Q2 | 12,305 | 0.0088 | 0.0346 | 0.0343 |
  | Q3 | 12,304 | 0.0084 | 0.0356 | 0.0356 |
  | **Q4 highest risk** | 12,305 | 0.0086 | 0.0337 | **0.0343** (4.0×) |

- **Photos matter most where tabular data is weakest:** brand-new products have no sales, and new customers have no history (section 6.5).
- **Tabular data matters most where photos are weakest:** what an individual returning customer will buy *again* is mostly in their history.

---

## 6. How helpful and impactful is it?

### 6.1 The full system vs the alternatives (test week)

| System | MAP@12 all 68,984 buyers | MAP@12 returning | Hit@12 returning | MAP@12 new/lapsed |
|---|---|---|---|---|
| Last week's best-sellers | 0.0087 | 0.0092 | 6.5% | 0.0077 |
| Part B recommender (retrained here) | 0.0282 | 0.0364 | 13.2% | 0.0077 |
| **Full system** | **0.0287** | **0.0367** | **13.6%** | **0.0089** |

- **Full system vs best-sellers:** +0.0200 MAP@12 for all buyers (CI 0.0191 to 0.0211).
- **Full system vs Part B:**
  - +0.0006 for all buyers (CI 0.0002 to 0.0009). This is clear, and comes mostly from the segment lists for new customers.
  - For returning customers alone, +0.0003 (CI −0.0002 to 0.0007): not clear.

(Part B scored 0.0368 in its own script. Here it is retrained on the same 50,000-customer training sample as the full system, so the comparison is like for like.)

**In plain numbers.** 13.6% of returning customers bought at least one of their 12 recommendations, against 6.5% for best-sellers. That is about **3,500 more customers out of 49,219** in one week who were shown something they went on to buy. This is an offline result: it shows the system predicts purchases. It does not prove the recommendations caused them; an A/B test would measure that.

### 6.2 What each input is worth (remove it, retrain, compare)

Returning customers, MAP@12 change vs the full system, paired bootstrap over customers:

| Input removed | MAP@12 change | 95% CI | Verdict |
|---|---|---|---|
| **Customer table** (age, club, news, churn risk, age-band best-sellers) | **−2.3%** | −3.2% to −1.1% | clearly helps |
| **Style fingerprint** (photo look-alikes and photo similarity) | **−1.9%** | −3.1% to −0.7% | clearly helps |
| All photo input | −1.2% | −2.5% to +0.1% | borderline |
| Churn-risk score | −0.4% | −1.3% to +0.6% | no measurable effect |
| Photo attribute taste (attribute bank) | +0.8% | −0.2% to +1.8% | no measurable effect |
| Photo attributes replaced by description attributes | +0.9% | −0.3% to +2.0% | no measurable effect |
| New-launch candidates | +0.8% | −0.2% to +2.0% | no measurable effect on MAP |

Removing "all photo input" costs less than removing the fingerprint alone. The photo-attribute features have a slightly negative (not significant) effect, so dropping them along with the fingerprint partly offsets the loss.

**Why the 93 photo details don't help the ranker, even though customers repeat them.** For a returning customer, past purchases and catalog shares already capture those habits, so the details add no new information. They become useful where there is no history.

**Where the ranking signal comes from** (share of LightGBM gain):

| Input family | Share | Top features |
|---|---|---|
| Purchase history | 52% | days since the customer last bought the item (30%), last week's sales (8%) |
| Customer table | 21% | item's share of the customer's age band's purchases (19%), age |
| Catalog labels | 14% | product type, garment group, share in the item's audience |
| Product photos | 13% | photo similarity to the customer's style (2%), photo-attribute matches |

Importance shows what the model leans on, not what it needs. Section 6.2's ablations measure the need.

### 6.3 New or lapsed customers

29% of test-week buyers (19,765) had no purchases in the previous 12 weeks, so there is no history to personalise from. Segment best-sellers from the customer table lift their MAP@12 from 0.0077 to 0.0089 (+16%). This is the main reason the full system beats Part B over all buyers.

### 6.4 Customers at risk of lapsing

See the table in section 5. The full system is 4.0× best-sellers for the riskiest quarter, the same ratio as for everyone. A retention campaign can therefore use the churn model to pick *who*, and the recommender to pick *what*.

### 6.5 Brand-new products

- **The problem.** 667 products launched in the test week, and 4,346 returning customers bought one. Launches have no sales, so a ranker trained on purchases learns they are rarely the single most likely buy. Given launch candidates, the full system put a launch in only 0.15% of its slots.
- **The fix: reserve slots.** We reserve the last 1 to 3 of the 12 slots for launches and compare five rules for filling them. The rule was picked on the validation week (`H_launch_slots.png`).

| Launches ranked by | Launch buyers shown a launch they bought (2 slots) | MAP@12 cost (2 slots) |
|---|---|---|
| **written-description attribute match** (93 details) | **2.9%** | −1.0% |
| photo similarity (fingerprint) | 2.1% | −1.1% |
| full-system score | 2.0% | −1.1% |
| photo-read attribute match | 1.9% | −1.1% |
| catalog-label match | 1.6% | −1.1% |
| no reserved slots | 0.1% | 0 |

Paired bootstrap on the share of launch buyers, 2 slots:
- **Description details beat photo similarity in both weeks:** +0.8 points on test (CI 0.3 to 1.4), +0.6 on validation (CI 0.0 to 1.2).
- **Photo similarity beat catalog labels in the test week:** +0.5 points (CI 0.0 to 1.0). In the validation week it did not (−0.2, CI −0.8 to +0.4).

With 3 slots, description details reach 3.9% of launch buyers.

**Reading.** For launches, the more detailed the product description, the better:
- **H&M's written description** works best. It exists on launch day, like the photo.
- **The photo** is second and close behind. Its read-out of the details nearly matches the description (1.9% vs 2.9% here; AUC 0.91 in section 2.3).
- **The five catalog labels** are least useful.

For a retailer whose new items have a photo but no good description (marketplace sellers, supplier uploads), the photo model is the way to get those details.

---

## 7. How this relates to our earlier work

| Earlier piece | What it found | How it shows up now |
|---|---|---|
| **Original churn model** (`code/tabular_analysis.py`) | 5 models, best AUC 0.744; recency and frequency drive returns | Rebuilt on a leak-free snapshot (AUC 0.70 with 12 weeks of history). It now picks *who* to contact, and we showed the recommender works for that group (section 5) |
| **Original image CNN** (`code/image_analysis.py`, 64 px, 9 groups) | 86% accuracy, best of 4 models | Our small from-scratch CNN repeats that result (product-group F1 0.86). A pretrained ResNet-18 at 128 px goes further: F1 0.92, plus type, colour, pattern and audience |
| **Link 1:** photo taste features in the churn model | Photos barely help predict *who* returns (GBT AUC +0.0003, CI 0.00001 to 0.00065) | Confirmed again: the churn score uses no photos, and photos are used for *what* to show instead |
| **Link 2:** churn picks who, photos vs labels pick what | Catalog labels beat photo-only picks (hit@12 1.7% vs 1.2%); adding photos to a history model changed hit@12 by +0.0001 (not significant) | With proper candidate generation and a ranker, the photo fingerprint now adds a clear **1.9%** to MAP@12. The who/what split from Link 2 is the backbone of the final system |
| **Link 3:** forecasting a new product's first-month sales | Adding the photo raised R² from 0.614 to 0.629 (+0.016, CI 0.011 to 0.020); clear in 2 of 3 periods | The attribute bank reads "launch strength" from the photo alone (Spearman 0.49); labels + photo reach 0.66 |
| **Part C: brand-new products (the strong link)** | Ranking all 667 launches: photo similarity raised MAP@12 by 25–68% over tags or labels alone, CIs above zero in both weeks. Photo tags were as good as catalog labels | Still holds when launches are ranked against each other (a "new for you" list). Inside the full system, with only 2 slots, the photo is second to the written description, and its edge over catalog labels is clear in one week only (section 6.5) |
| **Part D: the photo's hidden knowledge** | 32 details at AUC 0.70–0.985; customers repeat details 1.3–2.3× | Extended to 93 details and 61 types (`07`), and fed into the recommender. Useful for launches, redundant for returning customers |

**The overall arc.**
1. The original project treated customers and photos as two separate problems.
2. Links 1–3 tested three bridges between them. Photos did not help predict churn (Link 1). They helped a little in ranking (Link 2). They helped forecast new-product sales (Link 3).
3. Part C found the strongest bridge: brand-new products.
4. The final system puts all of these in one place. Each data source has the job it proved good at, and every claim is backed by a remove-and-retrain test.

---

## 8. Limits

- **Offline evaluation, one test week.**
  - Results come from September 2020, during the pandemic, when shopping shifted online.
  - One validation week and one test week may not represent other seasons.
  - Hits show the system predicts purchases, not that it causes them.
- **Candidates cap what any ranker can find.** The ~55 candidates contain 8.1% of test-week purchases, and 5.8% of launch purchases.
- **"New launch" means first sold that week.** This stands in for H&M's launch calendar, which the company knows in advance. It slightly favours launches: every one sold at least once.
- **Training data was sampled.** Training used 50,000 returning customers per week, to keep the run under 7 minutes.
- **The churn model sees only 12 weeks of history,** so it is weaker than the original (AUC 0.70 vs 0.744).
- **Photos:**
  - 128 px hides fine textures such as lace and melange.
  - Products outside the 9 trained groups are tagged "Other".
  - 61,964 of 105,542 products have a photo in our cache; the rest get no photo features.
- **No size data.** Fit can be read from photos, but not size.
- **Associations, not causes.** This applies to basket rules, feature importance and "customers repeat details".

---

## 9. How to reproduce

Install `final_project/requirements.txt` and put the Kaggle zip and `transactions_train.csv` in the repo root. Then run from `final_project/`:

| Script | What it does | Time (Apple M4) |
|---|---|---|
| `01_data_prep.py` | compact tables, image dataset, 128 px photo cache | ~1.5 min |
| `02_image_models.py` | classic ML vs small CNN vs ResNet-18; exports tags and fingerprints | ~22 min |
| `03_basket_analysis.py` | basket rules | ~10 s |
| `04_recommender_models.py` | Part B recommender: 5 tuned models | ~3.5 min |
| `05_cold_start_bridge.py` | Part C: new products, labels vs photo tags vs photo similarity | ~1.5 min |
| `06_embedding_deep_dive.py` | Part D: 32 hidden details, price, taste lift | ~1.5 min |
| `07_attribute_bank.py` | 93 details, 61 types, season, price, launch strength for every product | ~1 min |
| `08_full_recommender.py` | churn model + complete recommender + ablations + launch slots | ~6.5 min |

On macOS, `lightgbm` must be imported before `torch`, and torch uses one CPU thread when both are loaded. The scripts already do this.

**Outputs** are in `final_project/results/`:
- tables: `H_system_results.csv`, `H_bootstrap.csv`, `H_launch_slots.csv`, `H_launch_slot_bootstrap.csv`, `H_churn_model.csv`, `H_at_risk.csv`, `H_cold_segments.csv`, `H_feature_importance.csv`, `G_attribute_probe.csv`, `G_fine_types.csv`, …
- charts: `H_system_map.png`, `H_ablation.png`, `H_input_importance.png`, `H_at_risk.png`, `H_launch_slots.png`, `G_attribute_families.png`, `G_fine_types.png`

The raw Kaggle files and the processed data in `final_data/` are not shared, as the competition rules require.

---

## 10. Suggested slides

1. **One system, three data sources.** The diagram in section 4 plus `H_system_map.png`: 3.3× best-sellers for all 68,984 buyers.
2. **What the photo model sees.** `A_model_comparison.png` and `G_attribute_families.png`: ResNet-18 wins on every tag, and its fingerprint reads 93 details at median AUC 0.91, including 31 product types it was never taught.
3. **What each input is worth.** `H_ablation.png`: customer table +2.3%, photo look-alikes +1.9%; the churn score and photo details add nothing to ranking, and we say so.
4. **Who and what.** `H_at_risk.png`: the churn model picks who to contact (AUC 0.70), and the recommender works just as well for them (4.0× best-sellers).
5. **New products.** `H_launch_slots.png` with Part C's `C_cold_start_map.png`: photos rank launches 25–68% better than labels in a new-arrivals list. In 2 reserved slots, description details lead (2.9% of launch buyers) and photos come second (2.1%).
