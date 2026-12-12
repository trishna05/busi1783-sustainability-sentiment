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

# %% [markdown]
# **Part 2:** supervised sentiment classifiers (TF-IDF + four classifiers), majority-class baseline,
# held-out evaluation with clustered bootstrap confidence intervals.

# %%
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.base import clone
from sklearn.metrics import precision_recall_fscore_support, classification_report

LAB = ["negative", "neutral", "positive"]; L2I = {l: i for i, l in enumerate(LAB)}
train = df[df.split == "train"].reset_index(drop=True); test = df[df.split == "test"].reset_index(drop=True)
Xtr, Xte = train["text_full"], test["text_full"]
ytr, yte = train["label"].map(L2I).values, test["label"].map(L2I).values
gtr = train["pair_id"].values

def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=30000, strip_accents="unicode")

specs = {
    "Logistic regression": (LogisticRegression(max_iter=3000), {"clf__C": [0.3, 1, 3, 10], "clf__class_weight": [None, "balanced"]}),
    "Linear SVM": (LinearSVC(), {"clf__C": [0.03, 0.1, 0.3, 1], "clf__class_weight": [None, "balanced"]}),
    "Multinomial naive Bayes": (MultinomialNB(), {"clf__alpha": [0.1, 0.3, 1.0]}),
    "Random forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=2), {"clf__min_samples_leaf": [1, 3], "clf__class_weight": [None, "balanced_subsample"]}),
}
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)   # the vectoriser is refitted inside every training fold

def fit_all():
    out = {}
    base = Pipeline([("tfidf", tfidf()), ("clf", DummyClassifier(strategy="most_frequent"))]).fit(Xtr, ytr)
    out["Majority-class baseline"] = {"est": base, "cv": None, "params": {}}
    for name, (clf, grid) in specs.items():
        t0 = time.time()
        gs = GridSearchCV(Pipeline([("tfidf", tfidf()), ("clf", clf)]), grid, scoring="f1_macro", cv=cv, n_jobs=2, refit=True)
        gs.fit(Xtr, ytr, groups=gtr)
        i = gs.best_index_
        out[name] = {"est": gs.best_estimator_, "cv": (float(gs.cv_results_["mean_test_score"][i]), float(gs.cv_results_["std_test_score"][i])),
                     "params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}, "secs": round(time.time() - t0, 1)}
        print(name, out[name]["cv"], out[name]["params"], out[name]["secs"], "s", flush=True)
    return out

models = cached("models", fit_all)
pred = {n: m["est"].predict(Xte) for n, m in models.items()}
# lexicon comparators (no training; they never see star ratings)
pred["VADER (lexicon, untrained)"] = test["vader_label"].map(L2I).values
pred["TextBlob (lexicon, untrained)"] = test["tb_label"].map(L2I).values

# %% [markdown]
# ## Held-out evaluation with product-set-clustered bootstrap CIs

# %%
def mf1(y, p):
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3).astype(float)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))

clusters = test["pair_id"].values
uniq = np.unique(clusters); idx_by = {u: np.where(clusters == u)[0] for u in uniq}
B = 1000; brng = np.random.default_rng(SEED)
boot_idx = [np.concatenate([idx_by[u] for u in brng.choice(uniq, size=len(uniq), replace=True)]) for _ in range(B)]
def boot(fn):
    return np.array([fn(ix) for ix in boot_idx])

res = {}
for n, p in pred.items():
    b = boot(lambda ix: mf1(yte[ix], p[ix]))
    pr, rc, f1, _ = precision_recall_fscore_support(yte, p, labels=[0, 1, 2], zero_division=0)
    res[n] = {"accuracy": float((p == yte).mean()), "macro_precision": float(pr.mean()), "macro_recall": float(rc.mean()), "macro_f1": mf1(yte, p),
              "macro_f1_ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
              "f1_per_class": dict(zip(LAB, map(float, f1))), "recall_per_class": dict(zip(LAB, map(float, rc))), "precision_per_class": dict(zip(LAB, map(float, pr))),
              "cv": models[n]["cv"] if n in models else None, "params": models[n]["params"] if n in models else None}
    res[n]["_boot"] = b
trained = [n for n in specs]
best = max(trained, key=lambda n: res[n]["macro_f1"])
R["best_model"] = best
diff = {}
for n in pred:
    if n == "Majority-class baseline":
        continue
    d = boot(lambda ix: mf1(yte[ix], pred[n][ix]) - mf1(yte[ix], pred["Majority-class baseline"][ix]))
    diff[n] = {"diff_vs_baseline": res[n]["macro_f1"] - res["Majority-class baseline"]["macro_f1"], "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
pair_diff = {}
for n in pred:
    if n in (best, "Majority-class baseline"):
        continue
    d = boot(lambda ix: mf1(yte[ix], pred[best][ix]) - mf1(yte[ix], pred[n][ix]))
    pair_diff[n] = {"best_minus_other": res[best]["macro_f1"] - res[n]["macro_f1"], "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    "p_boot": float(2 * min((d <= 0).mean(), (d >= 0).mean()))}
R["models"] = {n: {k: v for k, v in r.items() if k != "_boot"} for n, r in res.items()}
R["diff_vs_baseline"] = diff; R["best_vs_others"] = pair_diff
print(pd.DataFrame({n: {"acc": r["accuracy"], "mF1": r["macro_f1"], "lo": r["macro_f1_ci"][0], "hi": r["macro_f1_ci"][1]} for n, r in res.items()}).T.round(3))
print("best:", best)

# %% [markdown]
# ## Best model: confusion matrix, subgroup and sensitivity checks

# %%
pb = pred[best]
cm = confusion_matrix(yte, pb, labels=[0, 1, 2])
R["best_confusion"] = cm.tolist()
cl = test.claim.values == 1
sub = {}
for nm, mask in (("claim", cl), ("control", ~cl), ("consensus_only", test.consensus.values), ("non_consensus", ~test.consensus.values)):
    sub[nm] = {"n": int(mask.sum()), "macro_f1": mf1(yte[mask], pb[mask]), "accuracy": float((pb[mask] == yte[mask]).mean())}
dd = boot(lambda ix: mf1(yte[ix][cl[ix]], pb[ix][cl[ix]]) - mf1(yte[ix][~cl[ix]], pb[ix][~cl[ix]]))
sub["claim_minus_control"] = {"diff": sub["claim"]["macro_f1"] - sub["control"]["macro_f1"], "ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]}
R["best_subgroups"] = sub
print(json.dumps(sub, indent=1))

# %% [markdown]
# ## Out-of-fold predictions for every review in the sample (grouped by matched set); used in a robustness check for RQ1

# %%
def oof():
    est = clone(models[best]["est"])
    return cross_val_predict(est, df["text_full"], df["label"].map(L2I).values, cv=StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 1), groups=df["pair_id"].values, n_jobs=2)
df["oof_pred"] = cached("oof", oof)
R["oof_macro_f1"] = mf1(df["label"].map(L2I).values, df["oof_pred"].values)
print("OOF macro-F1", R["oof_macro_f1"])

# %% [markdown]
# **Part 3:** RQ1 (do claim products receive different sentiment?), RQ2 (what do reviewers talk about?), figures.

# %%
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from collections import Counter

C_CLAIM, C_CTRL, INK, GRID = "#257de0", "#f47230", "#1f2430", "#d9dce3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "axes.grid": False})
def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=300, facecolor="white"); plt.close(fig)

df["pos"] = (df.label == "positive").astype(int); df["neg"] = (df.label == "negative").astype(int); df["neu"] = (df.label == "neutral").astype(int)
df["verified_f"] = df["verified"].fillna(0).astype(float)
df["year_c"] = df["year"].clip(2015, 2023)
df["yr_f"] = df["year_c"].astype(int).astype(str); df["pair_f"] = df["pair_id"].astype(str)
cl_ids = df["pair_id"].values
ub = np.unique(cl_ids); ib = {u: np.where(cl_ids == u)[0] for u in ub}
brng = np.random.default_rng(SEED + 7)
BI = [np.concatenate([ib[u] for u in brng.choice(ub, len(ub), replace=True)]) for _ in range(1000)]

# %% [markdown]
# ## RQ1a. Descriptive: label shares, chi-square, Cramer's V, cluster-bootstrap CIs

# %%
ct = pd.crosstab(df.claim, df.label).reindex(columns=LAB)
chi2, p, dof, _ = stats.chi2_contingency(ct)
V = float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))
shares = {}
for g, nm in ((1, "claim"), (0, "control")):
    s = df[df.claim == g]
    shares[nm] = {l: float((s.label == l).mean()) for l in LAB}
    shares[nm]["n"] = int(len(s)); shares[nm]["mean_rating"] = float(s.rating.mean()); shares[nm]["median_words"] = float(s.n_words.median())
def diffs(col):
    out = []
    for ix in BI:
        d = df.iloc[ix]
        out.append(d.loc[d.claim == 1, col].mean() - d.loc[d.claim == 0, col].mean())
    return np.array(out)
share_diff = {}
for col, nm in (("pos", "positive"), ("neg", "negative"), ("neu", "neutral"), ("rating", "mean_rating")):
    obs = df.loc[df.claim == 1, col].mean() - df.loc[df.claim == 0, col].mean()
    b = diffs(col)
    share_diff[nm] = {"diff": float(obs), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
R["rq1_descriptive"] = {"crosstab": ct.to_dict(), "chi2": float(chi2), "dof": int(dof), "p": float(p), "cramers_v": V, "shares": shares, "diff_claim_minus_control": share_diff}
print(ct, "\n", json.dumps(R["rq1_descriptive"]["shares"], indent=1), "\n", json.dumps(share_diff, indent=1), "\nchi2", chi2, "p", p, "V", V)

# %% [markdown]
# ## RQ1b. Logistic regressions with cluster-robust standard errors (clustered by matched set) and average marginal effects

# %%
RHS = "claim + log_words + verified_f + log_title_words + log_pop + yr_f"
def fit_logit(y, data, rhs=RHS):
    m = smf.logit(f"{y} ~ {rhs}", data=data).fit(disp=0, cov_type="cluster", cov_kwds={"groups": data["pair_id"]})
    me = m.get_margeff(at="overall", method="dydx").summary_frame()
    row = me.loc["claim"]
    ci = m.conf_int().loc["claim"]
    return {"or": float(np.exp(m.params["claim"])), "or_ci": [float(np.exp(ci[0])), float(np.exp(ci[1]))], "coef": float(m.params["claim"]), "se": float(m.bse["claim"]),
            "p": float(m.pvalues["claim"]), "ame": float(row["dy/dx"]), "ame_ci": [float(row["Conf. Int. Low"]), float(row["Cont. Int. Hi."])], "n": int(m.nobs)}
rq1 = {}
for y in ("pos", "neg", "neu"):
    rq1[y] = fit_logit(y, df)
# robustness: alternative outcome definitions
dfo = df.copy(); dfo["pos_v"] = (dfo.vader_label == "positive").astype(int); dfo["neg_v"] = (dfo.vader_label == "negative").astype(int)
dfo["pos_o"] = (dfo.oof_pred == 2).astype(int); dfo["neg_o"] = (dfo.oof_pred == 0).astype(int)
rob = {"vader": {"pos": fit_logit("pos_v", dfo), "neg": fit_logit("neg_v", dfo)},
       "model_oof": {"pos": fit_logit("pos_o", dfo), "neg": fit_logit("neg_o", dfo)},
       "consensus_only": {"pos": fit_logit("pos", dfo[dfo.consensus]), "neg": fit_logit("neg", dfo[dfo.consensus])},
       "verified_only": {"pos": fit_logit("pos", dfo[dfo.verified_f == 1], RHS.replace("verified_f + ", "")), "neg": fit_logit("neg", dfo[dfo.verified_f == 1], RHS.replace("verified_f + ", ""))},
       "min_20_words": {"pos": fit_logit("pos", dfo[dfo.n_words >= 20]), "neg": fit_logit("neg", dfo[dfo.n_words >= 20])},
       "no_covariates": {"pos": fit_logit("pos", dfo, "claim"), "neg": fit_logit("neg", dfo, "claim")},
       "matched_set_fixed_effects": {}}
# conditional-style check: matched-set fixed effects via within-set linear probability model
for y in ("pos", "neg"):
    m = smf.ols(f"{y} ~ claim + log_words + verified_f + yr_f + pair_f", data=df).fit(cov_type="cluster", cov_kwds={"groups": df["pair_id"]})
    ci = m.conf_int().loc["claim"]
    rob["matched_set_fixed_effects"][y] = {"ame": float(m.params["claim"]), "ame_ci": [float(ci[0]), float(ci[1])], "p": float(m.pvalues["claim"]), "n": int(m.nobs)}
# ordinal outcome: stars (Mann-Whitney) as an extra check
mw = stats.mannwhitneyu(df.loc[df.claim == 1, "rating"], df.loc[df.claim == 0, "rating"])
rob["mann_whitney_stars"] = {"U": float(mw.statistic), "p": float(mw.pvalue)}
# heterogeneity: by era and by popularity tercile
het = {}
for nm, mask in (("year<=2019", df.year <= 2019), ("year>=2020", df.year >= 2020)):
    het[nm] = {y: fit_logit(y, df[mask], "claim + log_words + verified_f + log_title_words + log_pop") for y in ("pos", "neg")}
R["rq1_models"] = rq1; R["rq1_robustness"] = rob; R["rq1_heterogeneity"] = het
for y in rq1: print(y, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rq1[y].items()})

# %% [markdown]
# ## RQ2a. Aspect lexicon: which topics are mentioned, and does that differ for claim products?

# %%
ASPECTS = {
    "Packaging and container": r"\b(packag\w*|container\w*|bottle\w*|pump|lid|cap|jar|tube|box|wrapp\w*|seal\w*|leak\w*|spill\w*|dispens\w*)\b",
    "Scent and texture": r"\b(scent\w*|smell\w*|fragranc\w*|odou?r|aroma\w*|perfum\w*|texture\w*|greasy|sticky|thick|thin|creamy|silky|lather\w*)\b",
    "Effectiveness and results": r"\b(work\w*|result\w*|effective\w*|difference|improv\w*|clean\w*|moisturi[sz]\w*|hydrat\w*|soften\w*|smooth\w*|noticeabl\w*)\b",
    "Skin, hair and irritation": r"\b(skin|hair|scalp|face|rash\w*|irritat\w*|itch\w*|burn\w*|sensitive|allerg\w*|breakout\w*|acne|dry|oily)\b",
    "Price and value": r"\b(price\w*|cost\w*|cheap\w*|expensive|value|worth|money|afford\w*|overpriced|pricey|deal)\b",
    "Durability and quality": r"\b(quality|durab\w*|sturdy|flimsy|broke\w*|break\w*|cheaply|well made|poorly made|last\w*|fell apart|wear)\b",
    "Seller, delivery and authenticity": r"\b(ship\w*|deliver\w*|arriv\w*|seller|counterfeit|fake|authentic\w*|return\w*|refund\w*|damaged|expired|packaged)\b",
    "Sustainability and nature talk": r"\b(eco\w*|sustainab\w*|environment\w*|recycl\w*|biodegrad\w*|compost\w*|natural|organic|plastic|green|planet|earth|waste|vegan|cruelty)\b",
}
txt = df["text_full"].str.lower()
for a, pat in ASPECTS.items():
    df["asp_" + a] = txt.str.contains(pat, regex=True).astype(int)
asp_rows = []
for a in ASPECTS:
    c = "asp_" + a
    row = {"aspect": a}
    for nm, mask in (("all", df.label.notna()), ("negative", df.label == "negative"), ("positive", df.label == "positive")):
        sub = df[mask]
        s1 = sub.loc[sub.claim == 1, c].mean(); s0 = sub.loc[sub.claim == 0, c].mean()
        d = sub.assign(y=sub[c])
        m = smf.logit("y ~ claim + log_words + verified_f", data=d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d["pair_id"]})
        ame = m.get_margeff().summary_frame().loc["claim"]
        row.update({f"{nm}_claim": float(s1), f"{nm}_control": float(s0), f"{nm}_ame": float(ame["dy/dx"]), f"{nm}_lo": float(ame["Conf. Int. Low"]),
                    f"{nm}_hi": float(ame["Cont. Int. Hi."]), f"{nm}_p": float(m.pvalues["claim"])})
    asp_rows.append(row)
asp = pd.DataFrame(asp_rows)
# Holm correction across the eight aspects, within each stratum
from statsmodels.stats.multitest import multipletests
for nm in ("all", "negative", "positive"):
    asp[f"{nm}_p_holm"] = multipletests(asp[f"{nm}_p"], method="holm")[1]
asp.to_csv(f"{TAB}/aspects.csv", index=False)
R["rq2_aspects"] = asp.to_dict("records")
print(asp[["aspect", "all_claim", "all_control", "all_ame", "all_p_holm", "negative_claim", "negative_control", "negative_ame", "negative_p_holm", "positive_ame", "positive_p_holm"]].round(3).to_string())

# %% [markdown]
# ## RQ2b. Distinctive vocabulary: smoothed log-odds with an informative Dirichlet prior (Monroe et al., 2008)

# %%
from sklearn.feature_extraction.text import CountVectorizer
cvz = CountVectorizer(stop_words="english", min_df=10, token_pattern=r"(?u)\b[a-z][a-z]{2,}\b", lowercase=True)
Xall = cvz.fit_transform(df["text_full"]); vocab = np.array(cvz.get_feature_names_out())
prior = np.asarray(Xall.sum(0)).ravel() + 1.0; a0 = prior.sum()
def log_odds(mask_a, mask_b, top=15):
    ya = np.asarray(Xall[np.asarray(mask_a)].sum(0)).ravel(); yb = np.asarray(Xall[np.asarray(mask_b)].sum(0)).ravel()
    na, nb = ya.sum(), yb.sum()
    la = np.log((ya + prior) / (na + a0 - ya - prior)); lb = np.log((yb + prior) / (nb + a0 - yb - prior))
    delta = la - lb; var = 1 / (ya + prior) + 1 / (yb + prior); z = delta / np.sqrt(var)
    o = np.argsort(-z)
    up = [(vocab[i], float(z[i]), int(ya[i]), int(yb[i])) for i in o[:top]]
    dn = [(vocab[i], float(z[i]), int(ya[i]), int(yb[i])) for i in o[::-1][:top]]
    return up, dn
lo = {}
for lab in ("negative", "positive"):
    ma = ((df.claim == 1) & (df.label == lab)).values; mb = ((df.claim == 0) & (df.label == lab)).values
    lo[lab] = dict(zip(("claim_distinct", "control_distinct"), log_odds(ma, mb)))
R["rq2_logodds"] = lo
for lab in lo:
    print(lab, "claim:", [w for w, *_ in lo[lab]["claim_distinct"][:10]], "| control:", [w for w, *_ in lo[lab]["control_distinct"][:10]])

# %% [markdown]
# ## RQ2c. BERTopic (UMAP + HDBSCAN + c-TF-IDF) on all reviews
# The sentence-transformer weights are not downloadable in this environment, so the document embeddings are
# TF-IDF-weighted averages of pre-trained GloVe vectors (glove-wiki-gigaword-100). This is disclosed as a limitation.

# %%
from gensim.models import KeyedVectors
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN

def build_topics():
    kv = KeyedVectors.load_word2vec_format("/root/gensim-data/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz")
    tv = TfidfVectorizer(stop_words="english", min_df=5, token_pattern=r"(?u)\b[a-z][a-z]{2,}\b", sublinear_tf=True)
    T = tv.fit_transform(df["text_full"]); words = tv.get_feature_names_out()
    E = np.zeros((len(words), 100), dtype=np.float32); ok = np.zeros(len(words), bool)
    for i, w in enumerate(words):
        if w in kv.key_to_index:
            E[i] = kv[w]; ok[i] = True
    T2 = T.multiply(ok.astype(np.float32)).tocsr()
    emb = np.asarray(T2 @ E)
    u = np.linalg.svd(emb - emb.mean(0), full_matrices=False)[2][0]           # remove the first common component (Arora et al., 2017)
    emb = emb - np.outer(emb @ u, u); emb /= (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    tm = BERTopic(embedding_model=None, umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED),
                  hdbscan_model=HDBSCAN(min_cluster_size=50, min_samples=10, metric="euclidean", cluster_selection_method="leaf", prediction_data=True),
                  vectorizer_model=CountVectorizer(stop_words="english", min_df=1, token_pattern=r"(?u)\b[a-z][a-z]{2,}\b"), top_n_words=10, nr_topics=12, calculate_probabilities=False, verbose=False)
    topics, _ = tm.fit_transform(df["text_full"].tolist(), embeddings=emb)
    info = tm.get_topic_info()
    words_by_topic = {int(t): [w for w, _ in tm.get_topic(t)][:8] for t in info.Topic if t != -1}
    return {"topics": np.array(topics), "info": info, "words": words_by_topic}
tp = cached("bertopic", build_topics)
df["topic"] = tp["topics"]
R["bertopic"] = {"n_topics": int((df.topic >= 0).any() and df.topic.max() + 1), "outlier_share": float((df.topic == -1).mean()), "words": tp["words"],
                 "sizes": {int(k): int(v) for k, v in df.topic.value_counts().items()}}
print(R["bertopic"]["n_topics"], "topics; outliers", round(R["bertopic"]["outlier_share"], 3))
for t, w in tp["words"].items():
    print(t, R["bertopic"]["sizes"][t], w)

# %% [markdown]
# ## RQ2d. Topic shares by claim status (reviews assigned to a topic only; outliers reported separately)

# %%
asg = df[df.topic >= 0]
trows = []
for t in sorted(asg.topic.unique()):
    y = (asg.topic == t).astype(int)
    d = asg.assign(y=y)
    row = {"topic": int(t), "top_words": ", ".join(tp["words"][int(t)][:6]), "n": int(y.sum())}
    for nm, mask in (("all", asg.label.notna()), ("negative", asg.label == "negative")):
        sub = d[mask]
        if sub.y.sum() < 15 or sub.y.sum() == len(sub): row.update({f"{nm}_ame": np.nan, f"{nm}_p": np.nan}); continue
        row[f"{nm}_claim"] = float(sub.loc[sub.claim == 1, "y"].mean()); row[f"{nm}_control"] = float(sub.loc[sub.claim == 0, "y"].mean())
        m = smf.logit("y ~ claim + log_words", data=sub).fit(disp=0, cov_type="cluster", cov_kwds={"groups": sub["pair_id"]})
        ame = m.get_margeff().summary_frame().loc["claim"]
        row.update({f"{nm}_ame": float(ame["dy/dx"]), f"{nm}_p": float(m.pvalues["claim"])})
    trows.append(row)
tdf = pd.DataFrame(trows)
for nm in ("all", "negative"):
    ok = tdf[f"{nm}_p"].notna()
    tdf.loc[ok, f"{nm}_p_holm"] = multipletests(tdf.loc[ok, f"{nm}_p"], method="holm")[1]
tdf.to_csv(f"{TAB}/topics.csv", index=False)
R["rq2_topics"] = tdf.to_dict("records")
R["topic_outlier_share_by_claim"] = {"claim": float((df[df.claim == 1].topic == -1).mean()), "control": float((df[df.claim == 0].topic == -1).mean())}
print(tdf.round(3).to_string())

# %% [markdown]
# ## Figures

# %%
# Fig 1: label shares
fig, ax = plt.subplots(figsize=(6.4, 3.4))
y = np.arange(3)[::-1]; h = 0.34
for off, nm, col in ((h / 2, "claim", C_CLAIM), (-h / 2, "control", C_CTRL)):
    s = [shares[nm][l] * 100 for l in ("positive", "neutral", "negative")]
    n = shares[nm]["n"]
    se = [1.96 * np.sqrt(v / 100 * (1 - v / 100) / n) * 100 for v in s]
    ax.barh(y + off, s, height=h, color=col, label=f"Sustainability-claim products (n = {n:,})" if nm == "claim" else f"Matched conventional products (n = {n:,})")
    ax.errorbar(s, y + off, xerr=se, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    for yy, v in zip(y + off, s): ax.text(v + 3, yy, f"{v:.1f}%", va="center", fontsize=9)
ax.set_yticks(y); ax.set_yticklabels(["Positive (4-5 stars)", "Neutral (3 stars)", "Negative (1-2 stars)"]); ax.set_xlim(0, 85)
ax.set_xlabel("Share of reviews (%), with 95% CI (simple, unclustered)"); ax.legend(frameon=False, loc="lower right", fontsize=8.5)
save(fig, "fig1_label_shares")

# Fig 2: balance (love plot)
bal = pd.read_csv(f"{TAB}/balance.csv")
fig, ax = plt.subplots(figsize=(6.4, 3.2)); yy = np.arange(len(bal))[::-1]
ax.axvspan(-0.1, 0.1, color="#eef0f4", zorder=0)
ax.scatter(bal.smd_before, yy, s=40, facecolor="white", edgecolor=INK, label="Before matching", zorder=3)
ax.scatter(bal.smd_after, yy, s=40, color=C_CLAIM, label="After matching", zorder=3)
for a, b, v in zip(bal.smd_before, bal.smd_after, yy): ax.plot([a, b], [v, v], color=GRID, zorder=1)
ax.set_yticks(yy); ax.set_yticklabels(bal.covariate); ax.axvline(0, color=INK, lw=0.6); ax.set_xlabel("Standardised mean difference (claim minus conventional)")
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
save(fig, "fig2_balance")

# Fig 3: model comparison
names = ["Majority-class baseline", "VADER (lexicon, untrained)", "TextBlob (lexicon, untrained)", "Multinomial naive Bayes", "Random forest", "Linear SVM", "Logistic regression"]
fig, ax = plt.subplots(figsize=(6.6, 3.6)); yy = np.arange(len(names))
for i, n in enumerate(names):
    r = res[n]; col = C_CLAIM if n == best else "#9aa3b2"
    ax.barh(i, r["macro_f1"], color=col, height=0.6); ax.errorbar(r["macro_f1"], i, xerr=[[r["macro_f1"] - r["macro_f1_ci"][0]], [r["macro_f1_ci"][1] - r["macro_f1"]]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    ax.text(r["macro_f1_ci"][1] + 0.012, i, f"{r['macro_f1']:.3f}", va="center", fontsize=9)
ax.set_yticks(yy); ax.set_yticklabels(names); ax.set_xlim(0, 0.85); ax.set_xlabel("Macro-F1 on held-out test set (95% cluster-bootstrap CI)")
save(fig, "fig3_model_comparison")

# Fig 4: confusion matrix of the best model
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(4.4, 3.8))
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(3):
    for j in range(3): ax.text(j, i, f"{cmn[i, j]*100:.0f}%\n(n={cm[i, j]})", ha="center", va="center", fontsize=9, color="white" if cmn[i, j] > 0.55 else INK)
ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(LAB); ax.set_yticklabels(LAB); ax.set_xlabel("Predicted"); ax.set_ylabel("Star-rating label")
for s in ax.spines.values(): s.set_visible(False)
save(fig, "fig4_confusion")

# Fig 5: RQ1 marginal effects across specifications
rows = [("Main model", rq1["neg"], rq1["pos"]), ("VADER labels", rob["vader"]["neg"], rob["vader"]["pos"]), ("Out-of-fold classifier labels", rob["model_oof"]["neg"], rob["model_oof"]["pos"]),
        ("Consensus-label subset", rob["consensus_only"]["neg"], rob["consensus_only"]["pos"]), ("Verified purchases only", rob["verified_only"]["neg"], rob["verified_only"]["pos"]),
        ("Reviews of 20+ words", rob["min_20_words"]["neg"], rob["min_20_words"]["pos"]), ("No covariates", rob["no_covariates"]["neg"], rob["no_covariates"]["pos"])]
fig, axs = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
for ax, k, ttl in ((axs[0], 1, "Negative sentiment"), (axs[1], 2, "Positive sentiment")):
    for i, r in enumerate(rows):
        e = r[k]; ax.errorbar(e["ame"] * 100, len(rows) - 1 - i, xerr=[[(e["ame"] - e["ame_ci"][0]) * 100], [(e["ame_ci"][1] - e["ame"]) * 100]], fmt="o", color=C_CLAIM, ecolor=C_CLAIM, capsize=2, ms=5)
    ax.axvline(0, color=INK, lw=0.7); ax.set_title(ttl, fontsize=10, loc="left"); ax.set_xlabel("Claim minus conventional (pp)")
axs[0].set_yticks(range(len(rows))); axs[0].set_yticklabels([r[0] for r in rows][::-1])
fig.tight_layout(); save(fig, "fig5_rq1_effects")

# Fig 6: aspects (all reviews)
a2 = asp.sort_values("all_ame")
fig, ax = plt.subplots(figsize=(6.8, 3.8)); yy = np.arange(len(a2))
ax.errorbar(a2.all_ame * 100, yy, xerr=[(a2.all_ame - a2.all_lo) * 100, (a2.all_hi - a2.all_ame) * 100], fmt="o", color=C_CLAIM, ecolor=C_CLAIM, capsize=2, ms=5)
ax.axvline(0, color=INK, lw=0.7); ax.set_yticks(yy); ax.set_yticklabels(a2.aspect); ax.set_xlabel("Difference in share of reviews mentioning the aspect (claim minus conventional), percentage points")
for i, (v, p_) in enumerate(zip(a2.all_ame, a2.all_p_holm)):
    if p_ < 0.05: ax.text(a2.all_hi.iloc[i] * 100 + 0.4, i, "*", va="center", fontsize=12)
save(fig, "fig6_aspects")

# Fig 7: distinctive vocabulary (negative and positive reviews)
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8))
for ax, lab in zip(axs, ("negative", "positive")):
    up = lo[lab]["claim_distinct"][:8]; dn = lo[lab]["control_distinct"][:8]
    ws = [w for w, *_ in up][::-1] + [w for w, *_ in dn]; zs = [z for _, z, *_ in up][::-1] + [z for _, z, *_ in dn]
    ax.barh(range(len(ws)), zs, color=[C_CLAIM] * 8 + [C_CTRL] * 8, height=0.7); ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(range(len(ws))); ax.set_yticklabels(ws, fontsize=8.5); ax.set_title(f"{lab.capitalize()} reviews", fontsize=10, loc="left"); ax.set_xlabel("z-score of smoothed log-odds")
fig.tight_layout(); save(fig, "fig7_logodds")

# Fig 8: topics
tt = tdf.sort_values("all_ame")
fig, ax = plt.subplots(figsize=(7, 3.8)); yy = np.arange(len(tt))
lbl = [f"T{int(r.topic)}: {', '.join(r.top_words.split(', ')[:3])}" for r in tt.itertuples()]
ax.barh(yy, tt.all_ame * 100, color=[C_CLAIM if v > 0 else C_CTRL for v in tt.all_ame], height=0.65); ax.axvline(0, color=INK, lw=0.6)
ax.set_yticks(yy); ax.set_yticklabels(lbl, fontsize=8.5); ax.set_xlabel("Difference in topic share (claim minus conventional), percentage points of assigned reviews")
save(fig, "fig8_topics")

# Fig 9: label validation (star vs VADER) and sentiment by year
fig, ax = plt.subplots(figsize=(6.2, 3.2))
yr = df.groupby(["year_c", "claim"]).agg(neg=("neg", "mean"), n=("neg", "size")).reset_index()
for g, col, nm in ((1, C_CLAIM, "Claim"), (0, C_CTRL, "Conventional")):
    s = yr[yr.claim == g]; ax.plot(s.year_c, s.neg * 100, color=col, marker="o", ms=4, lw=1.6); ax.text(s.year_c.iloc[-1] + 0.12, s.neg.iloc[-1] * 100, nm, color=INK, va="center", fontsize=9)
ax.set_xlim(2014.7, 2024.2); ax.set_xlabel("Review year (2015 includes earlier years; 2023 includes later years)"); ax.set_ylabel("Negative reviews (%)")
save(fig, "fig9_negative_by_year")

# %% [markdown]
# ## Save everything

# %%
R["figures"] = sorted(os.listdir(FIG))
json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else float(o) if isinstance(o, (np.floating,)) else str(o))
pd.DataFrame({n: {k: v for k, v in r.items() if k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")} | {"ci_lo": r["macro_f1_ci"][0], "ci_hi": r["macro_f1_ci"][1]} for n, r in res.items()}).T.round(4).to_csv(f"{TAB}/models.csv")
print("saved", len(R["figures"]), "figures")
