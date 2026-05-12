import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def filter_items(df: pd.DataFrame, min_item_interactions: int = 1) -> pd.DataFrame:
    counts = df.groupby("itemId")["userId"].count()
    keep = counts[counts >= min_item_interactions].index
    removed = len(counts) - len(keep)
    df_out = df[df["itemId"].isin(keep)].copy()
    print(f"  Item filter: kept {len(keep):,} items "
          f"(removed {removed:,} with < {min_item_interactions} appearances)")
    return df_out


# =============================================================================
# 2. ID REMAPPING  (unchanged from original)
# =============================================================================

def remap_ids(
        df: pd.DataFrame,
        df_text: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:

    user_map = {uid: i for i, uid in enumerate(sorted(df["userId"].unique()))}
    item_map = {iid: i for i, iid in enumerate(sorted(df["itemId"].unique()))}

    df = df.copy()
    df["userId"] = df["userId"].map(user_map)
    df["itemId"] = df["itemId"].map(item_map)

    df_text = df_text.copy()
    df_text["userId"] = df_text["userId"].map(user_map)
    df_text["itemId"] = df_text["itemId"].map(item_map)

    # Drop topic rows whose user/item was removed by the item filter
    df_text = df_text.dropna(subset=["userId", "itemId"])
    df_text["userId"] = df_text["userId"].astype(int)
    df_text["itemId"] = df_text["itemId"].astype(int)

    id_maps = {
        "user": {str(k): v for k, v in user_map.items()},
        "item": {str(k): v for k, v in item_map.items()},
    }
    print(f"  Remapped {len(user_map):,} users, {len(item_map):,} items "
          f"to 0-based IDs")
    return df, df_text, id_maps


# =============================================================================
# 3. ORGANIC STRATIFICATION  (replaces hide_cold_users)
# =============================================================================

def stratify_by_n(
        df: pd.DataFrame,
        df_text: pd.DataFrame,
        cohort_bins: List[int],
        warm_min: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:

    user_counts = df.groupby("userId").size().rename("n_interactions")

    cohort_interactions: Dict[str, pd.DataFrame] = {}
    cohort_topics: Dict[str, pd.DataFrame] = {}

    for n in cohort_bins:
        if n >= warm_min:
            continue
        label = f"n={n}"
        uids = user_counts[user_counts == n].index
        if len(uids) == 0:
            print(f"  Cohort {label:10s}: 0 users — skipped")
            continue
        cohort_interactions[label] = df[df["userId"].isin(uids)].copy()
        cohort_topics[label] = df_text[df_text["userId"].isin(uids)].copy()
        print(f"  Cohort {label:10s}: {len(uids):6,} users  "
              f"({len(cohort_interactions[label]):,} interactions)")

    warm_label = f"n>={warm_min}"
    warm_uids = user_counts[user_counts >= warm_min].index

    df_warm = df[df["userId"].isin(warm_uids)].copy()
    df_topics_warm = df_text[df_text["userId"].isin(warm_uids)].copy()

    cohort_interactions[warm_label] = df_warm
    cohort_topics[warm_label] = df_topics_warm

    print(f"  Cohort {warm_label:10s}: {len(warm_uids):6,} users  "
          f"({len(df_warm):,} interactions)  ← training population")

    total_users = user_counts.shape[0]
    covered_users = sum(len(df_c["userId"].unique())
                        for df_c in cohort_interactions.values())
    uncovered = total_users - covered_users
    if uncovered > 0:
        print(f"\n  Note: {uncovered:,} users not assigned to any cohort "
              f"(n_u not in bins and < warm_min={warm_min}).")
        print(f"  Consider adding intermediate bins to cohort_bins.")

    return df_warm, df_topics_warm, cohort_interactions, cohort_topics


def compute_meta(
        df_all: pd.DataFrame,
        df_warm: pd.DataFrame,
        cohort_interactions: Dict[str, pd.DataFrame],
        rating_scale: tuple,
        text_dim: int,
        warm_min: int,
        cohort_bins: List[int],
) -> dict:

    all_counts = df_all.groupby("userId")["itemId"].count()
    warm_counts = df_warm.groupby("userId")["itemId"].count()

    cohort_sizes = {
        label: {
            "n_users": int(df_c["userId"].nunique()),
            "n_interactions": int(len(df_c)),
        }
        for label, df_c in cohort_interactions.items()
    }

    n_users_all = df_all["userId"].nunique()
    n_items = df_all["itemId"].nunique()
    n_inter_all = len(df_all)

    return {
        "n_users_total": n_users_all,
        "n_users_warm": df_warm["userId"].nunique(),
        "n_items": n_items,
        "n_interactions": n_inter_all,
        "sparsity": round(1 - n_inter_all / (n_users_all * n_items), 6),
        "avg_per_user_all": round(float(all_counts.mean()), 2),
        "avg_per_user_warm": round(float(warm_counts.mean()), 2),
        "avg_per_item": round(float(n_inter_all / n_items), 2),
        # experiment config
        "warm_min": warm_min,
        "cohort_bins": cohort_bins,
        "rating_scale": list(rating_scale),
        "text_dim": text_dim,
        # cohort breakdown
        "cohorts": cohort_sizes,
        # full distribution percentiles
        "interaction_percentiles": {
            str(p): int(np.percentile(all_counts, p))
            for p in [10, 25, 50, 75, 90, 95]
        },
    }


# =============================================================================
# 5. SAVE
# =============================================================================

def save_artefacts(
        out_dir: str,
        df_warm: pd.DataFrame,
        df_text_warm: pd.DataFrame,
        cohort_interactions: Dict[str, pd.DataFrame],
        cohort_topics: Dict[str, pd.DataFrame],
        id_maps: dict,
        meta: dict,
) -> None:
    """
    Save all artfacts under out_dir/.
    """
    os.makedirs(out_dir, exist_ok=True)
    cohorts_dir = os.path.join(out_dir, "cohorts")
    os.makedirs(cohorts_dir, exist_ok=True)

    # warm interactions (training population)
    df_warm.to_csv(f"{out_dir}/interactions.csv", index=False)
    df_text_warm.to_csv(f"{out_dir}/user_topics.csv", index=False)

    # item topics derived from warm users only (what the model sees)
    text_cols = [c for c in df_text_warm.columns
                  if c not in ("userId", "itemId") and not pd.isna(c)]
    df_item_topics = (
        df_text_warm[df_text_warm["itemId"].notna()]
        [["itemId"] + [c for c in text_cols if c in df_text_warm.columns]]
        .drop_duplicates("itemId")
    )
    df_item_topics.to_csv(f"{out_dir}/item_topics.csv", index=False)

    with open(f"{out_dir}/id_maps.json", "w") as f:
        json.dump(id_maps, f, indent=2)
    with open(f"{out_dir}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # cohort files
    for label, df_c in cohort_interactions.items():
        safe_label = label.replace(">=", "gte")
        df_c.to_csv(f"{cohorts_dir}/{safe_label}_interactions.csv", index=False)
        cohort_topics[label].to_csv(
            f"{cohorts_dir}/{safe_label}_topics.csv", index=False
        )

    print(f"\n  Saved artefacts to {out_dir}/")
    print(f"  {meta['n_users_warm']:,} warm users  "
          f"{meta['n_items']:,} items  "
          f"sparsity={meta['sparsity']:.4%}")
    print(f"  Cohort files → {cohorts_dir}/")
    for label, sizes in meta["cohorts"].items():
        print(f"    {label:10s}: {sizes['n_users']:,} users")


# =============================================================================
# LOADER  (backwards-compatible + cohort-aware)
# =============================================================================

def load_preprocessed(out_dir: str) -> dict:

    interactions = pd.read_csv(f"{out_dir}/interactions.csv")
    user_topics = pd.read_csv(f"{out_dir}/user_topics.csv")
    item_topics = pd.read_csv(f"{out_dir}/item_topics.csv")

    with open(f"{out_dir}/meta.json") as f:
        meta = json.load(f)
    with open(f"{out_dir}/id_maps.json") as f:
        id_maps = json.load(f)

    result = {
        "interactions": interactions,
        "user_topics": user_topics,
        "item_topics": item_topics,
        "meta": meta,
        "id_maps": id_maps,
    }

    cohorts_dir = os.path.join(out_dir, "cohorts")
    cohorts: Dict[str, dict] = {}
    if os.path.isdir(cohorts_dir):
        for fname in sorted(os.listdir(cohorts_dir)):
            if not fname.endswith("_interactions.csv"):
                continue
            safe_label = fname.replace("_interactions.csv", "")
            label = safe_label.replace("gte", ">=")
            inter_path = os.path.join(cohorts_dir, fname)
            topic_path = os.path.join(cohorts_dir, f"{safe_label}_topics.csv")
            cohorts[label] = {
                "interactions": pd.read_csv(inter_path),
                "topics": pd.read_csv(topic_path)
                if os.path.exists(topic_path) else None,
            }
    result["cohorts"] = cohorts

    cold_path = f"{out_dir}/cold_interactions.csv"
    if os.path.exists(cold_path):
        result["cold_interactions"] = pd.read_csv(cold_path)
        cold_topics_path = f"{out_dir}/cold_user_topics.csv"
        if os.path.exists(cold_topics_path):
            result["cold_user_topics"] = pd.read_csv(cold_topics_path)

    return result


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess a dataset for the organic cold-start experiment."
    )
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["imdb", "rottentomatoes", "amazon", "tripadvisor"])
    parser.add_argument("--warm_min", type=int, default=10,
                        help="Minimum interactions for the warm (training) cohort. "
                             "Users with n_u >= warm_min train the model. "
                             "All other users are evaluation-only cohorts. "
                             "Default: 10")
    parser.add_argument("--cohort_bins", type=int, nargs="+",
                        default=[1, 2, 3, 5],
                        help="Exact n values to create cohorts for. "
                             "Users with n_u = k form cohort 'n=k'. "
                             "The warm cohort (n_u >= warm_min) is always added. "
                             "Default: 1 2 3 5")
    parser.add_argument("--min_item_interactions", type=int, default=1,
                        help="Items appearing fewer than this many times are removed. "
                             "Default: 1 (removes items with zero training appearances)")
    parser.add_argument("--rating_scale", type=float, nargs=2,
                        default=[1.0, 5.0], metavar=("MIN", "MAX"))
    parser.add_argument("--output_dir", type=str, default="processed")
    args = parser.parse_args()

    out_dir = os.path.join(args.output_dir, args.dataset)
    print(f"\nPreprocessing (organic): {args.dataset}")
    print(f"Output dir             : {out_dir}")
    print(f"Warm cohort            : n_u >= {args.warm_min}")
    print(f"Cohort bins            : {args.cohort_bins}")

    # ── Load raw files ────────────────────────────────────────────────────
    path_ds = "../../Dataset/dataset_panoptes/dataset/{}.csv"
    df = pd.read_csv(path_ds.format(args.dataset))
    df_topics = pd.read_csv(path_ds.format("topic_dist_" + args.dataset))
    df["userId"] = df["userId"].astype(int)
    df["itemId"] = df["itemId"].astype(int)
    df_topics["userId"] = df_topics["userId"].astype(int)
    df_topics["itemId"] = df_topics["itemId"].astype(int)

    topic_cols = [c for c in df_topics.columns if c.isdigit()]
    topic_dim = len(topic_cols)
    print(f"\n  Raw: {df['userId'].nunique():,} users  "
          f"{df['itemId'].nunique():,} items  "
          f"{len(df):,} interactions  "
          f"{topic_dim} topics")

    # ── Item-only filter (no user filter) ─────────────────────────────────
    df = filter_items(df, args.min_item_interactions)

    # Align topics to surviving items (all users still present)
    surviving_items = df["itemId"].unique()
    df_topics = df_topics[
        df_topics["itemId"].isin(surviving_items)
    ].copy()

    # ── Remap IDs across the full population ──────────────────────────────
    df, df_topics, id_maps = remap_ids(df, df_topics)

    # ── Aggregate topic profiles ──────────────────────────────────────────
    df_user_topics = (
        df_topics[topic_cols + ["userId"]]
        .dropna(subset=["userId"])
        .groupby("userId")[topic_cols]
        .mean()
        .reset_index()
    )
    df_item_topics = (
        df_topics[topic_cols + ["itemId"]]
        .dropna(subset=["itemId"])
        .groupby("itemId")[topic_cols]
        .mean()
        .reset_index()
    )
    print(f"  User topic rows: {len(df_user_topics):,}")
    print(f"  Item topic rows: {len(df_item_topics):,}")

    # ── Organic stratification ────────────────────────────────────────────
    print(f"\n  Stratifying {df['userId'].nunique():,} users by natural n_u:")
    df_warm, df_topics_warm, cohort_interactions, cohort_topics = stratify_by_n(
        df=df,
        df_text=df_user_topics,
        cohort_bins=args.cohort_bins,
        warm_min=args.warm_min,
    )

    # Combine user + item topics for warm users (used by hybrid models)
    df_topics_warm_full = pd.concat([
        df_topics_warm.assign(itemId=pd.NA),
        df_item_topics.assign(userId=pd.NA),
    ], ignore_index=True)

    # ── Metadata ──────────────────────────────────────────────────────────
    meta = compute_meta(
        df_all=df,
        df_warm=df_warm,
        cohort_interactions=cohort_interactions,
        rating_scale=tuple(args.rating_scale),
        text_dim=topic_dim,
        warm_min=args.warm_min,
        cohort_bins=args.cohort_bins,
    )

    # ── Save ──────────────────────────────────────────────────────────────
    save_artefacts(
        out_dir=out_dir,
        df_warm=df_warm,
        df_text_warm=df_topics_warm_full,
        cohort_interactions=cohort_interactions,
        cohort_topics=cohort_topics,
        id_maps=id_maps,
        meta=meta,
    )

    # ── Diagnostic: distribution of n_u ───────────────────────────────────
    p = meta["interaction_percentiles"]
    print(f"\n  Interaction count percentiles (all users):")
    print(f"    p10={p['10']}  p25={p['25']}  p50={p['50']}  "
          f"p75={p['75']}  p90={p['90']}  p95={p['95']}")
    print(f"\n  To adjust cohort granularity, re-run with e.g.:")
    print(f"  --cohort_bins 1 2 3 {p['25']} {p['50']} --warm_min {p['75']}")


if __name__ == "__main__":
    main()
