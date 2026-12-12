# %% [markdown]
# # Sustainability-claim sentiment on Amazon reviews: analysis notebook
# MSc Business Analytics Project (BUSI1783). Secondary data only: Amazon Reviews 2023
# (Hou et al., 2024). No Kaggle data, no simulated data. Reviewer IDs are never used.
#
# **Part 1:** load -> clean -> match claim and conventional products -> labels -> label validation.

# %%
import os, re, json, glob, math, warnings, pickle, time
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
SEED = 42
rng = np.random.default_rng(SEED)
OUT = "outputs"; FIG = f"{OUT}/figures"; TAB = f"{OUT}/tables"; CACHE = f"{OUT}/cache"
for d in (OUT, FIG, TAB, CACHE):
    os.makedirs(d, exist_ok=True)
R = {}            # every number quoted in the dissertation is stored here -> outputs/results.json

def cached(name, fn):
    p = f"{CACHE}/{name}.pkl"
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    obj = fn()
    pickle.dump(obj, open(p, "wb"))
    return obj

# %% [markdown]
# ## 1. Load the candidate pool (produced by prepare_sample.py from the real Amazon Reviews 2023 files)

# %%
pool_dirs = sorted(glob.glob("data/pools/*/"))
rev = pd.concat([pd.read_csv(f"{d}/pool_reviews.csv.gz") for d in pool_dirs], ignore_index=True)
meta = pd.concat([pd.read_csv(f"{d}/pool_meta.csv.gz") for d in pool_dirs], ignore_index=True)
logs = {os.path.basename(d.rstrip('/')): json.load(open(f"{d}/sample_log.json")) for d in pool_dirs}
R["categories"] = [os.path.basename(d.rstrip('/')) for d in pool_dirs]
R["raw_lines_read"] = {c: l["categories"][c]["review_lines_read"] for l in logs.values() for c in l["categories"]}
R["meta_lines_read"] = {c: l["categories"][c]["meta_lines_read"] for l in logs.values() for c in l["categories"]}
R["claim_products_flagged"] = {c: l["categories"][c]["meta_claim_flagged"] for l in logs.values() for c in l["categories"]}
R["eligible_reviews_pool"] = {c: l["categories"][c]["eligible_reviews"] for l in logs.values() for c in l["categories"]}
R["pool_reviews"] = int(len(rev)); R["pool_products"] = int(len(meta))
stages = [("Pool reviews (capped at 20 per product)", len(rev))]

# %% [markdown]
# ## 2. Cleaning: HTML removal, short/duplicate texts, language

# %%
def clean(s):
    s = re.sub(r"<[^>]+>", " ", str(s))
    s = re.sub(r"&\w+;", " ", s)
    return re.sub(r"\s+", " ", s).strip()

rev["title"] = rev["title"].fillna("")
rev["text_full"] = (rev["title"].map(clean) + ". " + rev["text"].map(clean)).str.strip(". ")
rev["n_words"] = rev["text_full"].str.split().str.len()
n0 = len(rev)
rev = rev[rev["n_words"] >= 5]
stages.append(("After removing texts under 5 words", len(rev)))
rev = rev.drop_duplicates(subset=["text_full"], keep="first")
stages.append(("After removing exact duplicate texts", len(rev)))

from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0
def lang_of(t):
    try:
        return detect(t[:400])
    except Exception:
        return "unk"
rev["lang"] = cached("lang", lambda: rev["text_full"].map(lang_of).tolist())
R["language_counts_top"] = rev["lang"].value_counts().head(5).to_dict()
rev = rev[rev["lang"] == "en"].copy()
stages.append(("After keeping English-language reviews", len(rev)))
rev["year"] = pd.to_datetime(rev["timestamp"], unit="ms").dt.year
rev["verified"] = rev["verified_purchase"].astype(float)
rev["log_words"] = np.log(rev["n_words"])
print(stages)

# %% [markdown]
# ## 3. Matched comparison group (product level)
# Claim products are matched to conventional products in the same category on (i) popularity (log of the
# product rating count, quintiles of the claim distribution), (ii) price availability/tercile, and
# (iii) title similarity (TF-IDF cosine, claim words removed). Average rating is deliberately NOT matched
# on: it is part of the outcome. Up to K=2 controls per claim product, without replacement.

# %%
K = 2
prod = meta[meta["parent_asin"].isin(rev["parent_asin"])].copy()
prod["price_num"] = pd.to_numeric(prod["price"], errors="coerce")
prod["log_pop"] = np.log10(prod["rating_number"].clip(lower=1))
edges = np.quantile(prod.loc[prod.claim == 1, "log_pop"], [0.2, 0.4, 0.6, 0.8])
prod["pop_bin"] = np.digitize(prod["log_pop"], edges)
t_edges = np.quantile(prod["price_num"].dropna(), [1/3, 2/3])
prod["price_tier"] = np.where(prod["price_num"].isna(), 0, np.digitize(prod["price_num"], t_edges) + 1)
CLAIM_RE = re.compile(r"\b(biodegradable|compostable|recyclable|recycled|eco-friendly|eco friendly|environmentally friendly|"
                      r"environmentally-friendly|sustainable|sustainably|plastic-free|plastic free|zero waste|zero-waste|"
                      r"carbon neutral|carbon-neutral|planet-friendly)\b", re.I)
prod["title_clean"] = prod["title"].map(lambda t: CLAIM_RE.sub(" ", str(t)))
from sklearn.feature_extraction.text import TfidfVectorizer
tv = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=2)
T = tv.fit_transform(prod["title_clean"])
prod = prod.reset_index(drop=True)
# coarse product type: k-means on an SVD of the claim-free title TF-IDF (used for strict matching and as fixed effects)
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
Z = normalize(TruncatedSVD(60, random_state=SEED).fit_transform(T))
prod["ptype"] = KMeans(n_clusters=30, n_init=5, random_state=SEED).fit_predict(Z)
terms = np.array(tv.get_feature_names_out())
ptype_terms = {int(k): ", ".join(terms[np.asarray(T[prod.ptype.values == k].mean(axis=0)).ravel().argsort()[::-1][:5]]) for k in range(30)}
R["ptype_terms"] = ptype_terms
claim_idx = prod.index[prod.claim == 1].to_numpy()
ctrl_idx = prod.index[prod.claim == 0].to_numpy()
C = prod.loc[ctrl_idx]

def match_all():
    used = set(); pairs = {}; relax = {}; sims = []
    def cands(i, level):
        r = prod.loc[i]
        m = (C.category.values == r.category)
        if level == 0:   m &= (C.ptype.values == r.ptype) & (C.pop_bin.values == r.pop_bin) & (C.price_tier.values == r.price_tier)
        elif level == 1: m &= (C.ptype.values == r.ptype) & (C.pop_bin.values == r.pop_bin)
        elif level == 2: m &= (C.ptype.values == r.ptype) & (np.abs(C.pop_bin.values - r.pop_bin) <= 1)
        else:            m &= (np.abs(C.pop_bin.values - r.pop_bin) <= 1)
        return ctrl_idx[m]
    order = sorted(claim_idx, key=lambda i: len(cands(i, 0)))
    for i in order:
        got = []
        for level in range(4):
            cand = np.array([c for c in cands(i, level) if c not in used and c not in got])
            if len(cand) == 0:
                continue
            s = (T[cand] @ T[i].T).toarray().ravel()
            take = cand[np.argsort(-s)][: K - len(got)]
            got += list(take); sims += list(np.sort(s)[::-1][: len(take)])
            relax.setdefault(i, level)
            if len(got) >= K:
                break
        for c in got:
            used.add(c)
        pairs[i] = got
    return pairs, relax, sims

pairs, relax, sims = cached("match", match_all)
prod["pair_id"] = -1
for pid, (i, cs) in enumerate(pairs.items()):
    if len(cs) == 0:
        continue
    prod.loc[i, "pair_id"] = pid
    for c in cs:
        prod.loc[c, "pair_id"] = pid
matched = prod[prod.pair_id >= 0].copy()
R["matching"] = {"claim_products_available": int(len(claim_idx)), "claim_products_matched": int(((matched.claim == 1)).sum()),
                 "control_products_matched": int(((matched.claim == 0)).sum()), "K": K,
                 "relax_level_counts": {int(k): int(v) for k, v in pd.Series(relax).value_counts().items()},
                 "mean_title_cosine": float(np.mean(sims)), "median_title_cosine": float(np.median(sims))}

# %% [markdown]
# ## 4. Review-level sample: all clean reviews of claim products; for each matched set, as many control reviews as claim reviews (random)

# %%
rv = rev.merge(matched[["parent_asin", "pair_id", "claim", "log_pop", "price_tier", "price_num", "ptype", "title"]].rename(columns={"claim": "claim_p"}), on="parent_asin", how="inner")
rv["claim"] = rv["claim_p"].astype(int)
rv = rv.rename(columns={"title_x": "review_title", "title_y": "product_title"})
rv["log_title_words"] = np.log(rv["product_title"].str.split().str.len().clip(lower=1))
parts = []
for pid, g in rv.groupby("pair_id"):
    c = g[g.claim == 1]; k = g[g.claim == 0]
    parts.append(c)
    if len(c) and len(k):
        parts.append(k.sample(n=min(len(c), len(k)), random_state=SEED))
df = pd.concat(parts, ignore_index=True)
stages.append(("Final analysis sample (matched claim + control)", len(df)))
df["label"] = pd.cut(df["rating"], [0, 2.5, 3.5, 5.5], labels=["negative", "neutral", "positive"]).astype(str)
R["stages"] = stages
R["n_final"] = int(len(df)); R["n_claim"] = int((df.claim == 1).sum()); R["n_control"] = int((df.claim == 0).sum())
R["n_products_final"] = {"claim": int(df[df.claim == 1].parent_asin.nunique()), "control": int(df[df.claim == 0].parent_asin.nunique())}
R["n_sets_final"] = int(df.pair_id.nunique())
R["year_range"] = [int(df.year.min()), int(df.year.max())]
print(stages); print(df.groupby("claim").label.value_counts(normalize=True).round(3))

# %% [markdown]
# ## 5. Covariate balance before and after matching (standardised mean differences)

# %%
def smd(a, b):
    a = pd.Series(a).dropna(); b = pd.Series(b).dropna()
    sp = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sp) if sp > 0 else 0.0

pre = prod.copy(); pre["price_missing"] = pre.price_num.isna().astype(float); pre["title_len"] = pre.title.str.split().str.len()
post = matched.copy(); post["price_missing"] = post.price_num.isna().astype(float); post["title_len"] = post.title.str.split().str.len()
rows = []
for name, col in [("Product popularity (log10 rating count)", "log_pop"), ("Price not listed", "price_missing"), ("Title length (words)", "title_len")]:
    rows.append((name, smd(pre[pre.claim == 1][col], pre[pre.claim == 0][col]), smd(post[post.claim == 1][col], post[post.claim == 0][col])))
for name, col in [("Review year", "year"), ("Verified purchase", "verified"), ("Review length (log words)", "log_words")]:
    pre_r = rev.drop(columns=["claim"]).merge(prod[["parent_asin", "claim"]], on="parent_asin")
    rows.append((name, smd(pre_r[pre_r.claim == 1][col], pre_r[pre_r.claim == 0][col]), smd(df[df.claim == 1][col], df[df.claim == 0][col])))
bal = pd.DataFrame(rows, columns=["covariate", "smd_before", "smd_after"]).round(3)
bal.to_csv(f"{TAB}/balance.csv", index=False)
R["balance"] = bal.to_dict("records")
print(bal)

# %% [markdown]
# ## 6. Sentiment labels from star ratings, and independent validation
# Labels: 1-2 stars negative, 3 neutral, 4-5 positive. Independent measures: VADER and TextBlob lexicon
# scores computed on the review text (they never see the star rating).

# %%
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
sia = SentimentIntensityAnalyzer()
df["vader"] = cached("vader", lambda: [sia.polarity_scores(t)["compound"] for t in df["text_full"]])
df["tb"] = cached("tb", lambda: [TextBlob(t).sentiment.polarity for t in df["text_full"]])
df["vader_label"] = np.where(df.vader >= 0.05, "positive", np.where(df.vader <= -0.05, "negative", "neutral"))
df["tb_label"] = np.where(df.tb >= 0.05, "positive", np.where(df.tb <= -0.05, "negative", "neutral"))
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
LAB = ["negative", "neutral", "positive"]
def agree(a, b):
    return {"accuracy": accuracy_score(a, b), "macro_f1": f1_score(a, b, average="macro", labels=LAB),
            "kappa": cohen_kappa_score(a, b, labels=LAB), "kappa_weighted": cohen_kappa_score(a, b, labels=LAB, weights="linear")}
V = {}
for nm, col in [("VADER", "vader_label"), ("TextBlob", "tb_label")]:
    V[nm] = {"all": agree(df.label, df[col]), "claim": agree(df[df.claim == 1].label, df[df.claim == 1][col]),
             "control": agree(df[df.claim == 0].label, df[df.claim == 0][col])}
    nn = df[df.label != "neutral"]
    V[nm]["polar_only_accuracy"] = float(accuracy_score(nn.label, nn[col].replace("neutral", "positive")))
V["confusion_star_vs_vader"] = confusion_matrix(df.label, df.vader_label, labels=LAB).tolist()
V["spearman_rating_vader"] = float(df[["rating", "vader"]].corr(method="spearman").iloc[0, 1])
V["consensus_share"] = float((df.label == df.vader_label).mean())
df["consensus"] = (df.label == df.vader_label)
R["validation"] = V
print(json.dumps(V, indent=1, default=float)[:1500])

# %% [markdown]
# ## 7. Train/test split: 80/20, stratified by label, grouped by matched set (no leakage across a set)

# %%
from sklearn.model_selection import StratifiedGroupKFold
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
tr_idx, te_idx = next(sgkf.split(df, df.label, groups=df.pair_id))
df["split"] = "train"; df.loc[df.index[te_idx], "split"] = "test"
R["split"] = {"train": int((df.split == "train").sum()), "test": int((df.split == "test").sum()),
              "test_claim_share": float(df[df.split == "test"].claim.mean()), "train_claim_share": float(df[df.split == "train"].claim.mean()),
              "label_share_train": df[df.split == "train"].label.value_counts(normalize=True).round(4).to_dict(),
              "label_share_test": df[df.split == "test"].label.value_counts(normalize=True).round(4).to_dict()}
print(R["split"])

# %%
json.dump(R, open(f"{OUT}/results_part1.json", "w"), indent=1, default=float)
df.to_pickle(f"{CACHE}/df.pkl")
