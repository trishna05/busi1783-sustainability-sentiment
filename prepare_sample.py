#!/usr/bin/env python3
"""
prepare_sample.py  --  Step 1 of the dissertation pipeline.

Streams the Amazon Reviews 2023 data (McAuley Lab; Hou et al., 2024) and writes a
compact, reproducible candidate pool of reviews + product metadata for ONE or MORE
categories.  Nothing is simulated: every row written comes from the real files.

What it does (all stages are logged to sample_log.json so Chapter 3 can report the counts):
  1. Stream the metadata file; flag "sustainability-claim" products when a claim term
     appears in the product title, feature bullets or description (word-boundary regex).
  2. Keep ALL flagged products (up to --max-claim-products) and a seeded random
     reservoir of non-flagged products (--max-pool-products) as the control pool.
  3. Stream the review file; keep reviews of kept products, at most --max-per-product
     per product, with at least --min-chars characters of text.
  4. Randomly sample --claim-reviews and --control-reviews per category (seeded).
  5. Drop reviewer IDs.  Write  pool_reviews.csv.gz  and  pool_meta.csv.gz.

Usage (streams directly from HuggingFace, no big download):
    pip install huggingface_hub pandas
    python prepare_sample.py --categories All_Beauty Beauty_and_Personal_Care \
        Home_and_Kitchen Grocery_and_Gourmet_Food --out pool

Usage (files you already downloaded):
    python prepare_sample.py --categories All_Beauty \
        --local-dir /path/to/folder/with/jsonl/files --out pool
      (expects  <Category>.jsonl[.gz]  and  meta_<Category>.jsonl[.gz]  in that folder)
"""
import argparse, gzip, io, json, os, random, re, sys, time
from collections import defaultdict

CLAIM_TERMS = [
    "biodegradable", "compostable", "recyclable", "recycled", "eco-friendly",
    "eco friendly", "environmentally friendly", "environmentally-friendly",
    "sustainable", "sustainably", "plastic-free", "plastic free", "zero waste",
    "zero-waste", "carbon neutral", "carbon-neutral", "planet-friendly",
]
CLAIM_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in CLAIM_TERMS) + r")\b", re.I)

HF_REPO = "datasets/McAuley-Lab/Amazon-Reviews-2023"


def open_stream(category, kind, local_dir):
    """Return a text-mode line iterator for reviews (kind='review') or meta (kind='meta')."""
    name = category if kind == "review" else f"meta_{category}"
    if local_dir:
        for ext in (".jsonl", ".jsonl.gz"):
            p = os.path.join(local_dir, name + ext)
            if os.path.exists(p):
                return gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, encoding="utf-8")
        raise FileNotFoundError(f"{name}.jsonl(.gz) not found in {local_dir}")
    from huggingface_hub import HfFileSystem  # streams with HTTP range requests
    sub = "review_categories" if kind == "review" else "meta_categories"
    fs = HfFileSystem()
    return io.TextIOWrapper(fs.open(f"{HF_REPO}/raw/{sub}/{name}.jsonl", "rb"), encoding="utf-8")


def flat(x):
    if x is None:
        return ""
    if isinstance(x, (list, tuple)):
        return " ".join(str(i) for i in x)
    return str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--local-dir", default=None)
    ap.add_argument("--out", default="pool")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-meta-lines", type=int, default=1_500_000)
    ap.add_argument("--max-review-lines", type=int, default=6_000_000)
    ap.add_argument("--max-claim-products", type=int, default=6000)
    ap.add_argument("--max-pool-products", type=int, default=20000)
    ap.add_argument("--max-per-product", type=int, default=5)
    ap.add_argument("--min-chars", type=int, default=20)
    ap.add_argument("--claim-reviews", type=int, default=3000, help="per category")
    ap.add_argument("--control-reviews", type=int, default=6000, help="per category")
    a = ap.parse_args()

    import pandas as pd
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    log = {"args": vars(a), "claim_terms": CLAIM_TERMS, "categories": {}}
    all_rev, all_meta = [], []

    for cat in a.categories:
        t0 = time.time()
        st = defaultdict(int)
        claim, pool_rows = {}, []
        seen_pool = 0
        print(f"[{cat}] streaming metadata ...", flush=True)
        for i, line in enumerate(open_stream(cat, "meta", a.local_dir)):
            if i >= a.max_meta_lines:
                break
            try:
                m = json.loads(line)
            except Exception:
                st["meta_bad_json"] += 1
                continue
            st["meta_lines_read"] += 1
            pid = m.get("parent_asin")
            title = m.get("title") or ""
            if not pid or not title:
                st["meta_missing_id_or_title"] += 1
                continue
            text = " ".join([title, flat(m.get("features")), flat(m.get("description"))])
            hits = sorted({h.lower() for h in CLAIM_RE.findall(text)})
            row = {
                "category": cat, "parent_asin": pid, "main_category": m.get("main_category"),
                "title": title, "average_rating": m.get("average_rating"),
                "rating_number": m.get("rating_number"), "price": m.get("price"),
                "store": m.get("store"),
                "categories": "|".join(m.get("categories") or []),
                "claim_terms": "|".join(hits), "claim": int(bool(hits)),
                "claim_in_title": int(bool(CLAIM_RE.search(title))),
            }
            if hits:
                st["meta_claim_flagged"] += 1
                if len(claim) < a.max_claim_products:
                    claim[pid] = row
            else:
                seen_pool += 1                      # standard reservoir sampling (Algorithm R)
                if len(pool_rows) < a.max_pool_products:
                    pool_rows.append(row)
                else:
                    j = rng.randint(0, seen_pool - 1)
                    if j < a.max_pool_products:
                        pool_rows[j] = row
        pool = {r["parent_asin"]: r for r in pool_rows}
        keep = {**claim, **pool}
        st["claim_products_kept"] = len(claim)
        st["control_pool_products_kept"] = len(pool)
        print(f"[{cat}] kept {len(claim)} claim + {len(pool)} control-pool products; streaming reviews ...", flush=True)

        per_prod = defaultdict(int)
        rows = []
        for i, line in enumerate(open_stream(cat, "review", a.local_dir)):
            if i >= a.max_review_lines:
                break
            st["review_lines_read"] += 1
            try:
                r = json.loads(line)
            except Exception:
                st["review_bad_json"] += 1
                continue
            pid = r.get("parent_asin")
            if pid not in keep:
                continue
            st["review_of_kept_product"] += 1
            body = (r.get("text") or "").strip()
            if len(body) < a.min_chars or r.get("rating") is None:
                st["review_too_short_or_no_rating"] += 1
                continue
            if per_prod[pid] >= a.max_per_product:
                st["review_over_product_cap"] += 1
                continue
            per_prod[pid] += 1
            rows.append({
                "category": cat, "parent_asin": pid, "rating": r.get("rating"),
                "title": r.get("title"), "text": body, "timestamp": r.get("timestamp"),
                "helpful_vote": r.get("helpful_vote"),
                "verified_purchase": r.get("verified_purchase"),
            })
        df = pd.DataFrame(rows)
        st["eligible_reviews"] = len(df)
        if df.empty:
            print(f"[{cat}] WARNING: no eligible reviews", file=sys.stderr)
            log["categories"][cat] = dict(st)
            continue
        df["claim"] = df["parent_asin"].map(lambda p: int(p in claim))
        parts = []
        for flag, quota in ((1, a.claim_reviews), (0, a.control_reviews)):
            sub = df[df["claim"] == flag]
            parts.append(sub.sample(n=min(quota, len(sub)), random_state=a.seed))
            st[f"sampled_{'claim' if flag else 'control'}_reviews"] = len(parts[-1])
        samp = pd.concat(parts, ignore_index=True)
        used = set(samp["parent_asin"])
        all_rev.append(samp)
        all_meta.append(pd.DataFrame([v for k, v in keep.items() if k in used]))
        st["seconds"] = round(time.time() - t0, 1)
        log["categories"][cat] = dict(st)
        print(f"[{cat}] done: {dict(st)}", flush=True)

    pd.concat(all_rev, ignore_index=True).to_csv(os.path.join(a.out, "pool_reviews.csv.gz"), index=False)
    pd.concat(all_meta, ignore_index=True).to_csv(os.path.join(a.out, "pool_meta.csv.gz"), index=False)
    with open(os.path.join(a.out, "sample_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print("Wrote pool_reviews.csv.gz, pool_meta.csv.gz and sample_log.json to", a.out)


if __name__ == "__main__":
    main()
