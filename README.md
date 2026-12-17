# Keep Them Coming Back: IS 675 Team 8

Customer churn prediction and product-image classification on the H&M
Personalized Fashion Recommendations dataset (2018–2020).

**Team 8:** Ojas Suratkar, Riya Pradhan, Pranaykumar Panchal, Vidhi Doshi

For a plain-language overview, see [IS675_Team8_Project_Simple.md](IS675_Team8_Project_Simple.md).
For the full write-up, see [IS675_Team8_Project_Explained.md](IS675_Team8_Project_Explained.md).

## Contents

| Path | What it is |
|---|---|
| `build_datasets.py` | Builds the customer churn table and image manifest from the raw Kaggle files |
| `finish_images.py` | Copies the sampled product images out of the competition zip |
| `.work/resize.py` | Resizes sampled images to 64×64 and saves them as `.npy` shards |
| `code/tabular_analysis.py` | Churn models (tabular) and their figures |
| `code/image_analysis.py` | Product-image classifiers and their figures |
| `code/link1/` | Link 1: CNN photo embeddings turned into customer taste features, tested in the churn models |
| `figures/link1/` | Link 1 results: tables (CSV) and charts |
| `code/link2/`, `figures/link2/` | Link 2: churn model picks who to win back, photos vs catalog labels pick what to show them |
| `code/link3/`, `figures/link3/` | Link 3: forecasting a new product's first-month sales from its photo, labels and launch info |
| `final_project/` | Final project: visual product tagging (Part A), purchase-history recommender (Part B), cold-start bridge for new products (Part C), what the photo model sees (Part D, attribute bank) and the complete recommender that joins photos, the customer table and purchase history. See below |
| `final_project/PROJECT_KUNDALI.md` | Complete project record: data collection, preparation, every model with its settings, metrics, all results, where the image model matters, leakage controls, reproduction |
| `final_project/PROJECT_REPORT.md` | Complete final report: what we built for photos and for tabular data, how they link, what each adds, and how it relates to Links 1–3 |
| `final_project/results/` | Final project result tables (CSV), charts (PNG) and `results_summary.md` |
| `data_dictionary.md` | Column definitions for the built datasets |
| `figures/` | Output charts and result tables |
| `IS675_Project_Proposal_HM.*` | Project proposal (PDF and slides) |

## Data

The data is not in this repo. It is about 35 GB, and the competition rules
do not allow sharing it again. To reproduce the results:

1. Download the data from
   [Kaggle: H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data).
2. Put `articles.csv`, `customers.csv` and `transactions_train.csv` (or their
   `.zip` files) in the repo root, plus the full competition zip for images.
3. Run, from the repo root:
   ```
   python build_datasets.py
   python finish_images.py      # repeat until it reports 0 remaining
   python .work/resize.py       # repeat until all shards exist
   ```
4. Optional, Link 1 (photo-based taste features in the churn model). These
   scripts use paths relative to the repo and need PyTorch and torchvision.
   On an Apple M4 they take about 50 minutes in total:
   ```
   python code/link1/s1_purchases.py          # who bought what, observation window only
   python code/link1/s2_images.py             # read photos from the Kaggle zip, ResNet-50 embeddings
   python code/link1/s3_team_cnn.py           # retrain team CNN, 128-number embeddings
   python code/link1/s4_customer_features.py  # taste profile, style spread, taste drift
   python code/link1/s5_churn_compare.py      # 5 models with/without photo features, CIs, 5-fold CV
   python code/link1/s5b_feature_families.py  # what each feature family adds on its own
   python code/link1/s6_figures.py            # charts -> figures/link1/
   ```
5. Optional, Links 2 and 3 (run after Link 1; about 10 minutes together):
   ```
   python code/link2/s1_next_purchases.py && python code/link2/s2_embed_candidates.py
   python code/link2/s3_recommend.py && python code/link2/s4_figures.py
   python code/link3/s1_launch_data.py && python code/link3/s2_forecast.py
   python code/link3/s3_robustness.py && python code/link3/s4_figures.py
   ```
6. Final project (needs only the Kaggle zip in the repo root; processed data goes
   to `final_data/fp/`, results to `final_project/results/`). Install
   `final_project/requirements.txt`, then run from `final_project/`:
   ```
   python 01_data_prep.py           # ~1.5 min: compact parquet tables, image dataset, 128px photo cache
   python 02_image_models.py        # ~22 min on Apple M4 (MPS): classic ML vs small CNN vs ResNet-18, exports tags + embeddings
   python 03_basket_analysis.py     # ~10 s: attribute-level association rules
   python 04_recommender_models.py  # ~3.5 min: candidates, features, 5 tuned models, MAP@12
   python 05_cold_start_bridge.py   # ~1.5 min: new products, catalog labels vs CNN tags vs photo similarity
   python 06_embedding_deep_dive.py # ~1.5 min: what the photo fingerprint knows (fit, fabric, season, price) and customer taste lift
   python 07_attribute_bank.py      # ~1 min: 93 details, 61 product types, season, price level read from every photo
   python 08_full_recommender.py    # ~6.5 min: churn model + complete recommender (photos + customer table + history), ablations, launch slots
   ```
   On macOS, `lightgbm` must be imported before `torch`, and torch's CPU
   threads are set to 1 when both are loaded (otherwise two OpenMP runtimes
   crash or deadlock). The scripts already do this.
7. Run the scripts in `code/`. They contain hard-coded input and output paths
   near the top (`BASE`, `OUT`, and the `read_csv` path in
   `tabular_analysis.py`); point them at this folder before running.
