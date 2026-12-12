# Sentiment of sustainability-claim products on Amazon reviews (BUSI1783)

MSc Business Analytics project, University of Greenwich. Secondary data only: Amazon Reviews 2023 (Hou et al., 2024), category All_Beauty. No Kaggle data, no simulated data, reviewer IDs removed.

## Contents
- `prepare_sample.py` – builds the candidate pool from the raw McAuley Lab files (claim-term flagging, capped per product, seeded sampling, drops user_id).
- `data/pools/All_Beauty/` – the sampled pool actually analysed (`pool_reviews.csv.gz`, `pool_meta.csv.gz`, `sample_log.json`).
- `sustainability_sentiment_analysis.ipynb` – executed notebook: cleaning, matching, label validation, models, RQ1, RQ2, figures.
- `analysis_part1-3.py` – the same code as jupytext percent scripts.
- `outputs/` – `results.json` (every number in the report), `figures/` (300 dpi), `tables/`.

## Reproduce
1. `pip install -r requirements.txt` (Python 3.13).
2. Optional, to rebuild the pool: download `All_Beauty.jsonl` and `meta_All_Beauty.jsonl` from the Amazon Reviews 2023 dataset (https://amazon-reviews-2023.github.io/) and run `python prepare_sample.py --local-dir <folder> --categories All_Beauty --max-per-product 20 --claim-reviews 20000 --control-reviews 150000 --max-pool-products 40000 --seed 42 --out data/pools` (check `--help` for exact options).
3. Download GloVe `glove-wiki-gigaword-100` with gensim (`gensim.downloader`) for the BERTopic embeddings.
4. `jupyter nbconvert --to notebook --execute --inplace sustainability_sentiment_analysis.ipynb` (about 7 minutes on 2 CPUs).

Raw category files are not included because of size. Seed = 42 everywhere. Further categories can be added as extra folders in `data/pools/`.

Deviation: BERTopic uses TF-IDF-weighted GloVe embeddings (sentence-transformer weights were not available in the working environment).
