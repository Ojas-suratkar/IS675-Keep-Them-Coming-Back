# Keep Them Coming Back: results summary

Visual product tagging and purchase-history recommendations on the H&M Personalized Fashion Recommendations data (Kaggle, 2018–2020; academic use only).

## How the data connects

Each customer (`customer_id`) has transactions. Each transaction names a product (`article_id`). Each product has a catalog entry (group, type, colour, pattern, who it is for) and, for most products, a photo. Every model here follows that chain: what someone bought before, what those products are, and what they look like.

All models use only information from before the week they predict:

| Weeks (2020) | Used for |
|---|---|
| Aug 26 – Sep 1 and Sep 2 – 8 | Training |
| Sep 9 – 15 | Validation: picking settings and models |
| Sep 16 – 22 | Test: reported results |

Features come from the 12 weeks before each target week. The basket rules come from Jun 2 – Aug 25.

## Part A: reading product attributes from photos

We trained models to predict five attributes from a product photo:
- product group (9 classes)
- product type (top 30 + Other)
- colour (top 12 + Other)
- pattern (top 8 + Other)
- who it is for (Ladieswear, Menswear, Baby/Children, Divided = teen, Sport)

There were 25,136 photos, split 70/15/15 into train, validation and test. A further 3,364 products launched from Aug 26 were never shown to any model during training.

| Test macro-F1 (1.0 = perfect) | Group | Type | Colour | Pattern | Who it's for | Training time |
|---|---|---|---|---|---|---|
| Logistic Regression (hand-made features) | 0.71 | 0.52 | 0.49 | 0.28 | 0.44 | 4 s |
| Decision Tree | 0.58 | 0.34 | 0.45 | 0.24 | 0.35 | 18 s |
| Random Forest | 0.78 | 0.49 | 0.44 | 0.22 | 0.39 | 24 s |
| Gradient Boosted Trees | 0.82 | 0.54 | 0.54 | 0.34 | 0.53 | 112 s |
| Small CNN (PyTorch, from scratch, 64 px) | 0.86 | 0.61 | 0.53 | 0.35 | 0.53 | 294 s |
| **ResNet-18 (PyTorch, ImageNet-pretrained, 128 px)** | **0.92** | **0.74** | **0.60** | **0.52** | **0.69** | 388 s |

- **Winner: ResNet-18.** It starts from a network that already knows general shapes and textures, so it wins on every attribute. The biggest gains are on pattern and on who the product is for.
- **New products are tagged almost as well as old ones.** ResNet-18 accuracy on the 3,364 held-out new products vs the regular test photos:

  | Attribute | New products | Regular test photos |
  |---|---|---|
  | Group | 92% | 92% |
  | Type | 76% | 82% |
  | Colour | 73% | 72% |
  | Pattern | 70% | 71% |
  | Who it's for | 74% | 79% |

- **Where it fails** (share of each class it gets right):
  - "Top" 5%, confused with blouse, T-shirt and sweater
  - Dark Grey 22% and Beige 32%: similar shades
  - Lace 20% and Melange 23%: fine textures at low resolution
  - Divided (teen) 37%: looks like Ladieswear in a photo
- **Trade-off:** Logistic Regression gets 77% of ResNet's product-group score in 1% of the training time. Hand-made colour and texture features are weak for pattern and audience.

Outputs: tags and a 512-number style fingerprint (the network's internal description of each photo) for 61,964 products.
Charts: `A_model_comparison.png`, `A_sample_predictions.png`, `A_learning_curves.png`, `A_cm_resnet_*.png`.

## Part B: recommending what a customer buys next week

### Products bought together

Products bought together on the same day: 1.17 million baskets, 3.5 items on average, 73% with two or more items.

| Rule | How often | Lift |
|---|---|---|
| Bikini top → swimwear bottom | 74% of bikini-top baskets | 7.3× chance |
| Earring → necklace | | 9.9× |
| Heeled sandals → sandals | | 6.3× |
| Polo shirt → shirt | | 3.9× |
| Bra → underwear bottom | | 3.8× |
| Cardigan → sweater | | 3.2× |

These rules describe co-occurrence, not cause and effect. For example, bikini tops and bottoms are sold as matching sets.

### Recommender setup

For each customer, about 42 candidate products come from four sources:
- products they bought in the last 4 weeks
- last week's 24 best-sellers
- best-sellers of product types linked to their recent purchases by the basket rules
- the 12 products whose photo looks most like their past purchases

Each customer–product pair gets 43 features, about the customer, the product and how well the two match. Five models are tuned on the validation week. Negatives are downsampled to 4 per positive, and the models use class weights.

### Results on Sep 16–22

The test week has 49,219 customers with purchase history.

| Model | MAP@12 | Hit@12 | ROC-AUC (pairs) | Training time |
|---|---|---|---|---|
| Baseline: last week's best-sellers | 0.0092 | 6.5% | – | – |
| Logistic Regression | 0.0321 | 12.6% | 0.781 | 0.1 s |
| Decision Tree | 0.0321 | 12.3% | 0.769 | 0.9 s |
| Random Forest | 0.0364 | 13.2% | 0.800 | 5.5 s |
| **Gradient Boosted Trees** (picked on validation) | **0.0368** | **13.3%** | **0.807** | 11.1 s |
| Neural Network (PyTorch MLP) | 0.0337 | 13.1% | 0.797 | 4.1 s |

- **Personalised ranking is 4× better than recommending best-sellers.** Gradient Boosted Trees and Random Forest are statistically tied (difference 0.0004, 95% CI −0.0001 to 0.0008). Both beat the MLP, Logistic Regression and the Decision Tree.
- **About the pair-level scores (yes/no at a 0.5 cutoff):**
  - Only 0.56% of candidate pairs are actual purchases.
  - At the 0.5 threshold, Gradient Boosted Trees finds 62% of purchases, but only 1.8% of its "yes" calls are right (accuracy 81%).
  - That is why we judge the models on ranking (MAP@12, hit@12), which is how the recommendations would be used.
- **What drives purchases:**
  - Repeat behaviour: days since the customer last bought the item, and whether they bought it in the last 4 weeks.
  - What is selling now: last week's sales.
- **Photos help a little:**
  - Removing the photo features costs 0.0005 MAP@12.
  - Removing all photo input, including the look-alike candidates, costs 0.0013 (95% CI 0.0008–0.0018). That is about 3.5% of MAP@12: real, but small.
  - Photo look-alikes propose 13% of the purchases the candidates find. Repurchases propose 41% and best-sellers 52% (sources overlap).
- **Customers with no recent history get best-sellers.** That is 29% of test-week buyers. Counting them too, MAP@12 is 0.0285 vs 0.0087 for best-sellers alone.

Charts: `B_map12.png`, `B_feature_importance.png`, `B_cm_best.png`, `B_top_rules.png`.

## Part C: brand-new products (cold start)

**The question.** New products have no sales history, so the Part B recommender cannot rank them. Can photo tags stand in for a full catalog?

**The setup.**
- 667 products went on sale for the first time in the test week, all with photos.
- For each of the 4,346 customers who bought one, all 667 are ranked, using only the customer's history and the product's information.
- The product's information comes from either the catalog labels or the CNN's photo tags.

| Ranking uses | Test MAP@12 | Test Hit@12 | Validation-week MAP@12 |
|---|---|---|---|
| A: catalog labels (trained model) | 0.0112 | 5.1% | 0.0128 |
| B: CNN photo tags (trained model) | 0.0130 | 6.0% | 0.0143 |
| C: CNN photo tags + photo similarity | 0.0220 | 8.1% | 0.0179 |
| D: catalog labels + photo similarity | 0.0186 | 7.2% | 0.0196 |
| E: photo similarity only (no training) | 0.0232 | 8.4% | 0.0171 |
| Attribute-match rule, catalog labels | 0.0162 | 7.0% | 0.0133 |
| Attribute-match rule, CNN tags | 0.0142 | 6.9% | 0.0131 |
| Random order | 0.0055 | 2.4% | 0.0040 |

- **Photo tags are as good as catalog labels for new products.** The difference is not statistically clear in either week, and its direction flips depending on the method. The CNN gets 70–92% of the new products' tags right (`C_tag_accuracy_new.png`).
- **Photo similarity is the strongest single signal.** "Rank by how much the product looks like what this customer bought before" raises MAP@12 by:
  - 67–68% over tags or labels alone in the test week
  - 25–53% in the validation week

  The 95% confidence intervals exclude zero in both weeks. Only 1.6% of new-product purchases were the same design the customer had bought before, so this is broader style matching, not just "same item in a new colour".
- **A lesson from building it.** Our first models also saw each product's category directly. They learned which kinds of launches sold well in the training weeks, which did not carry over to later weeks, and ranked barely better than random. Restricting the models to how well a product matches the customer fixed this.
- **At-risk customers.** A churn model trained on an earlier snapshot (AUC 0.69) flagged 13% of these buyers as at risk of not returning. New-product recommendations work about as well for them: MAP@12 0.022 for version C in both groups. The at-risk group is small (580), so treat this as indicative.

Chart: `C_cold_start_map.png`.

## Part D: what the photo model really sees (06_embedding_deep_dive.py)

**The question.** The ResNet-18 was trained on five labels only. Does its internal 512-number description of each photo (the "fingerprint") also hold finer details it was never taught?

**How we tested it.**
- We fitted simple straight-line models ("probes") on the fingerprint. A straight-line model cannot invent knowledge, so a high score means the detail is already stored in the fingerprint.
- Targets came from H&M's written product descriptions, from two years of sales (season, price), and from H&M's style lines.
- Scoring used only the 40,599 products the network never saw. All colour versions of a design were kept together (5-fold, grouped by design).
- AUC means: given one product that has the detail and one that doesn't, how often the model ranks them correctly. 0.5 is a coin flip, 1.0 is perfect.

**Details it was never taught** (AUC from the photo fingerprint alone):

| Detail | AUC |
|---|---|
| Denim | 0.985 |
| Hood | 0.978 |
| High waist | 0.958 |
| Collar | 0.956 |
| Sleeveless / short sleeves | 0.945 / 0.944 |
| Knitted | 0.933 |
| Warm (padded, quilted, fleece) | 0.930 |
| Wool | 0.918 |
| Lace | 0.912 |
| Stretch | 0.900 |
| Zip | 0.896 |
| Slim fit | 0.881 |
| Loose / oversized fit | 0.825 |
| Straight cut | 0.812 |

**Season, style, price and trend:**

| Target | AUC |
|---|---|
| Sells in summer vs winter | 0.870 |
| Smart/tailored vs casual/street | 0.825 |
| Basic vs fancy jersey | 0.817 |
| Premium vs budget price *within the same product type* | 0.773 |
| Fashion-forward vs everyday basics | 0.695 |
| Whether a launch becomes a top seller of its type | 0.718 |

**Compared with H&M's own catalog labels:**
- The fingerprint alone beats the catalog labels on 20 of 32 targets. The biggest wins are sleeves, collar, fit and smart vs casual.
- The labels win on denim, knit, lace, wool, colour brightness, price and trend.
- Adding the fingerprint to the labels improves every one of the 32, with 95% CIs above zero. The largest gains:

  | Target | AUC added to catalog labels |
  |---|---|
  | Smart vs casual | +0.09 |
  | Short sleeves | +0.09 |
  | Sleeveless | +0.08 |
  | Slim fit | +0.07 |
  | Loose fit | +0.07 |
  | Premium price | +0.07 |

- **Price as a number:** the fingerprint ranks products of the same type by price with Spearman correlation 0.42. Fingerprint plus labels gives 0.54, against 0.43 for labels alone.

**Fine types it lumped together.** The network's type head knows only "Sweater" and "Jacket"; hoodies, cardigans, blazers and coats all went into "Other". Even so, the fingerprint tells the six apart 80% of the time (guessing the most common type: 46%).

| Type | Correctly identified |
|---|---|
| Sweater | 93% |
| Jacket | 90% |
| Blazer | 83% |
| Hoodie | 60% |
| Cardigan | 33% (mostly mistaken for sweaters) |
| Coat | 14% (mostly mistaken for jackets) |

**The link to customers.** People keep buying the same details. We looked at the 33,168 test-week buyers with at least 5 purchases in the 12 weeks before. For each detail, the top 10% of customers by past share of it are this many times as likely as the average customer to buy it next week:

| Detail | From descriptions | Read from photos alone |
|---|---|---|
| Lace | 2.2× | 2.3× |
| Dressy fabric | 1.8× | 2.0× |
| Hood | 2.0× | 1.9× |
| Denim | 1.9× | 1.9× |
| Warm | 1.7× | 1.8× |
| Loose / oversized fit | 1.8× | 1.6× |
| Slim fit | 1.4× | 1.5× |

Across all 25 details the lift is 1.3–2.4× from descriptions and 1.3–2.3× from photos alone. Premium price is weaker: 1.3× from real prices, 1.2× from photos. Some of this reflects category habits (lace buyers are often lingerie shoppers), so read these as association, not cause.

**Not testable:**
- Size: there is no size data in this dataset.
- "Varsity": only 4 products mention it.
- "Muffler" and "overcoat" are not H&M terms; they fall under scarf and coat.

Charts: `F_probe_auc.png`, `F_fine_types.png`, `F_taste_lift.png`. Tables: `F_probe_auc.csv`, `F_fine_types.csv`, `F_price_within_type.csv`, `F_taste_lift.csv`.

## Part E: the attribute bank (07_attribute_bank.py)

The same probe method as Part D, extended to everything we could label, for every product with a photo:
- **93 details** from the written descriptions: median AUC **0.91** from the photo alone, against 0.89 for catalog labels.
  - Photo beats the labels on 59 of 93.
  - Adding the photo to the labels improves 88 of 93.
  - The best families are neckline and collar (median 0.96), length and fit (0.93).
- **61 product types**, 31 of which the network was never trained to name: 71% named correctly (top-3: 90%). Examples: blazer 87%, coat 77%, hoodie 71%, cardigan 62%.
- **Season, price level within type, launch strength:** Spearman 0.50, 0.41 and 0.49 from the photo alone.
- Every product gets out-of-fold photo scores (`final_data/fp/attr_bank.parquet`), so new launches have them too.

Charts: `G_attribute_families.png`, `G_fine_types.png`. Tables: `G_attribute_probe.csv`, `G_fine_types.csv`, `G_continuous.csv`.

## Part F: the complete recommender (08_full_recommender.py)

One system for all 68,984 test-week buyers. It joins:
- purchase history
- the customer table: age, club, news, a churn-risk score, age-band best-sellers
- photos: style fingerprint, attribute bank, launches found by photo similarity

New or lapsed customers get best-sellers of their age band × fashion-news segment.

| | Best-sellers | Part B (retrained) | Full system |
|---|---|---|---|
| MAP@12, all buyers | 0.0087 | 0.0282 | **0.0287** |
| MAP@12, 49,219 returning customers | 0.0092 | 0.0364 | **0.0367** |
| MAP@12, 19,765 new or lapsed customers | 0.0077 | 0.0077 | **0.0089** |

- **Remove-and-retrain tests** (returning customers, 95% CI):
  - customer table −2.3% (−3.2% to −1.1%)
  - photo style fingerprint −1.9% (−3.1% to −0.7%)
  - churn score, photo attribute taste and launch candidates: no measurable effect
- **Churn model** (tabular, Jul 22 snapshot, lapse = no purchase in 28 days): AUC 0.70 held out, 0.69 a month later. The recommender is 4.0× best-sellers for the riskiest quarter, the same as for everyone.
- **New launches** rarely make the top 12 on merit. Reserving 2 of 12 slots costs about 1% of MAP@12. The share of launch buyers shown a launch they bought, by the rule that fills the slots:

  | Rule | Launch buyers reached |
  |---|---|
  | written-description details | 2.9% |
  | photo similarity | 2.1% |
  | catalog labels | 1.6% |

  - Descriptions beat photos in both weeks.
  - Photos beat catalog labels in the test week only.

Full write-up: [`../PROJECT_REPORT.md`](../PROJECT_REPORT.md). Charts: `H_system_map.png`, `H_ablation.png`, `H_input_importance.png`, `H_at_risk.png`, `H_launch_slots.png`.

## Limits

- **Photo coverage.**
  - The CNN learned from 25k photos covering 9 product groups. Products outside those groups get "Other".
  - At 128 px, fine textures such as lace and melange are hard to see.
- **2020 was unusual.** Store closures shifted shopping online and moved the usual seasonal peaks. A single test week, plus one validation week, may not represent other seasons.
- **Prices are scaled by Kaggle,** so only relative price features are meaningful.
- **Candidates cap what any ranker can find.** They contain 7.6% of test-week purchases.
- **"New product" means first sold in that week.** That stands in for H&M's launch calendar, which the company knows in advance.
- **Basket rules and feature importances show association, not cause.**
- **One addition to the original plan:** the CNN also predicts "who it's for" (index group). Earlier analyses showed this matters most for recommendations.
- **Leakage checks.** Features, candidates and basket rules use only data from before each target week. Models and settings were picked on the validation week. New products were never shown to the CNN during training.

## Suggested slides (pick 3–5)

1. **The problem and the data chain.** Customer → transactions → product → photo and catalog labels. H&M launches 400–1,000 new products every week (`eda_new_products.png`), so a recommender has to cope with products that have no history.
2. **Reading product attributes from photos.** `A_model_comparison.png` and `A_sample_predictions.png`. Pretrained ResNet-18 wins on every attribute and tags never-seen products about as well as old ones. Mention the failure cases: Top, Dark Grey, Lace, teen line.
3. **Personalised recommendations.** `B_map12.png` with `B_feature_importance.png`. 4× better than best-sellers. What drives purchases is repeat behaviour and what's trending now; photos add a small, measurable 3.5%.
4. **New products: where photos pay off.** `C_cold_start_map.png`. Photo tags can replace catalog labels, and "looks like what you bought before" is the best signal for brand-new products, raising MAP@12 by 25–68% over labels alone.
5. **What the photo model sees.** `F_probe_auc.png` with `F_taste_lift.png`. Trained on 5 labels, the fingerprint also knows hood, denim, sleeves, fit, fabric, season and price tier (AUC 0.77–0.99). Customers repeat those details 1.3–2.3× more than average, visible from photos alone.
6. **The complete system.** `H_system_map.png` with `H_ablation.png`. Photos, the customer table and history in one recommender: 3.3× best-sellers for all buyers. The customer table adds 2.3%, photo look-alikes 1.9%, and the churn model picks who to contact.
7. **Limits and next steps.**
   - Higher-resolution photos for texture.
   - More weeks and seasons.
   - Broader candidate generation.
   - Using the at-risk flag to target new-product messages.
