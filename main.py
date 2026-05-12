import argparse
import gc
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from utils import evaluate_all_groups, bpr_collate, rating_collate, stratify_by_n, WarmUserDataset

CROC_N_VALUES = [1, 2, 3, 5, 10, 20, 50]
GROUP_BINS = [1, 2, 3, 5, 10]


def build_model(total_items: int, embedding_dim: int,
                lr: float, dropout: float, device: str) -> CFAutoEncoder:
    return CFAutoEncoder(
        layer_sizes=[total_items, embedding_dim],
        nl_type="selu",
        is_constrained=True,
        learn_rate=lr,
        dp_drop_prob=dropout,
    ).to(device)


def run_approach(
        approach: str,
        model: CFAutoEncoder,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cohorts: Dict[str, pd.DataFrame],
        total_items: int,
        args,
        device: str,
) -> pd.DataFrame:
    """Train one approach and evaluate all cohorts."""

    print(f"\n{'=' * 60}")
    print(f"  Approach: {approach.upper()}")
    print(f"{'=' * 60}")

    ckpt = f"best_{approach}_{args.dataset}.pt"

    if approach == "bpr":
        train_bpr(model, args.epochs, train_loader, val_loader,
                  patience=args.patience, ckpt_path=ckpt)
    elif approach == "rating":
        train_rating(model, args.epochs, train_loader, val_loader,
                     patience=args.patience, ckpt_path=ckpt)
    else:
        raise ValueError(f"Unknown approach: {approach}")

    print(f"\nEvaluating cold-start cohorts — approach: {approach}")
    df_results = evaluate_all_groups(
        model=model,
        cohorts=cohorts,
        total_items=total_items,
        batch_size=args.batch_size,
        device=device,
        at_k=args.at_k,
        croc_n_values=CROC_N_VALUES,
    )
    df_results.insert(0, "approach", approach)
    df_results.insert(1, "dataset", args.dataset)
    df_results.insert(2, "seed", args.seed)
    return df_results


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["imdb", "rottentomatoes", "amazon", "tripadvisor"])
    parser.add_argument("--approach", type=str, default="both",
                        choices=["bpr", "rating", "both"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--embedding_dim", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--fold", type=int, default=4)
    parser.add_argument("--at_k", type=int, default=10)
    args = parser.parse_args()

    seed_everything(args.seed)

    # ── Load data ──────────────────────────────────────────────────────────
    print(f"\nLoading: processed/{args.dataset}")
    data = load_preprocessed(f"processed/{args.dataset}")
    df = data["interactions"]

    # All users are kept — cold users are identified by their natural n
    # (no artificial hide_users split needed for this experiment)
    TOTAL_USERS = int(df["userId"].max()) + 1
    TOTAL_ITEMS = int(df["itemId"].max()) + 1

    print(f"  Total users : {df['userId'].nunique()}")
    print(f"  Total items : {TOTAL_ITEMS}")

    # ── Stratify ALL users by natural interaction count ────────────────────
    print("\nStratifying users by natural interaction count:")
    cohorts = stratify_by_n(df, GROUP_BINS)

    # ── Warm-user split for training (users with n >= max bin) ────────────
    # We train on the warmest users only and evaluate on all cohorts
    warm_min = GROUP_BINS[-1]
    warm_users = (
        df.groupby("userId").size()
        .loc[lambda x: x >= warm_min].index.tolist()
    )
    df_warm = df[df["userId"].isin(warm_users)].copy()
    print(f"\nWarm training users (n>={warm_min}): {df_warm['userId'].nunique()}")

    train, val, _ = get_loocv_fold_normalized(df_warm, args.fold)
    train_matrix = create_sparse_matrix(train, TOTAL_USERS, TOTAL_ITEMS)

    train_pos = train.groupby("userId")["itemId"].apply(list).to_dict()
    val_pos = val.groupby("userId")["itemId"].apply(list).to_dict()

    warm_train_ds = WarmUserDataset(train_matrix, train_pos, TOTAL_ITEMS)
    warm_val_ds = WarmUserDataset(train_matrix, val_pos, TOTAL_ITEMS)

    # ── Validation loader — same for both approaches ───────────────────────
    # Uses rating collate (both approaches can be monitored with HR@k)
    val_loader = DataLoader(
        warm_val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=lambda b: {
            "ratings_in": torch.stack([x[1] for x in b]),
            "pos_item_id": torch.tensor([x[2] for x in b], dtype=torch.long),
        },
        num_workers=2,
    )

    # ── Run approaches ─────────────────────────────────────────────────────
    approaches = ["bpr", "rating"] if args.approach == "both" else [args.approach]
    all_results = []

    for approach in approaches:
        # fresh model for each approach
        model = build_model(TOTAL_ITEMS, args.embedding_dim,
                            args.lr, args.dropout, device)

        # approach-specific train loader (different collate)
        collate_fn = bpr_collate if approach == "bpr" else rating_collate
        train_loader = DataLoader(
            warm_train_ds, batch_size=args.batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=4,
        )

        df_res = run_approach(
            approach=approach,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            cohorts=cohorts,
            total_items=TOTAL_ITEMS,
            args=args,
            device=device,
        )
        all_results.append(df_res)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # ── Save results ───────────────────────────────────────────────────────
    os.makedirs("result_cold_users", exist_ok=True)
    df_final = pd.concat(all_results, ignore_index=True)

    # drop raw curve columns before saving (kept in memory for plotting)
    df_save = df_final.drop(columns=["_croc_pts", "_groc_pts"], errors="ignore")

    out_path = (
        f"result_cold_users/"
        f"{args.dataset}_{args.approach}_croc_groc_seed_{args.seed}.csv"
    )
    df_save.to_csv(out_path, index=False)
    print(f"\nResults saved → {out_path}")
    print(df_save.to_string(index=False))


if __name__ == "__main__":
    main()
