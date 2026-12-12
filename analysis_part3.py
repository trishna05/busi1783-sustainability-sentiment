# %% [markdown]
# **Part 3:** RQ1 (do claim products receive different sentiment?), RQ2 (what do reviewers talk about?), figures.

# %%
if "models" not in globals():
    exec(open("analysis_part2.py").read())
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
