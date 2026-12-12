# %% [markdown]
# **Part 2:** supervised sentiment classifiers (TF-IDF + four classifiers), majority-class baseline,
# held-out evaluation with clustered bootstrap confidence intervals.

# %%
if "df" not in globals():
    exec(open("analysis_part1.py").read())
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
