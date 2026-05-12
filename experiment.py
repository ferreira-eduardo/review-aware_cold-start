import gc
import os
import torch
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch.nn.functional as F
from typing import Dict, List, Tuple
from torch.utils.data import Dataset, DataLoader


from model.gated_ae import GatedHybridCFAutoEncoder
from model.ghc2f import GHC2F
from preprocess.preprocess import load_preprocessed
from torch.utils.data import DataLoader
from utils.cold_start import evaluate_cold_start_curve, cold_curve_to_dataframe
from utils.dataset_utils import create_sparse_matrix, RankingTrainDataset, train_collate_fn, loocv_collate_fn, \
    prepare_inputs, get_loocv_fold_normalized
from utils.train_model import train_model
from utils.utils import seed_everything


def load_model(model_name: str, TOTAL_USERS, TOTAL_ITEMS, topics_dim, embedding_dim, dropout, lr, device):
    models_map = {
        "ghc2f": GHC2F,
        "ghcf": GatedHybridCFAutoEncoder
    }

    model_class = models_map[model_name]

    model = model_class(
        layer_sizes=[TOTAL_ITEMS, 4096],
        num_users=TOTAL_USERS,
        num_items=TOTAL_ITEMS,
        topics_dim=topics_dim,
        topics_latent_dim=embedding_dim,
        nl_type="selu",
        dp_drop_prob=dropout,
        learn_rate=lr,
    ).to(device)

    return model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k_values", nargs="+", type=int,
                        default=[0, 1, 2, 5, 10, 20])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--fold", type=int, default=4)
    parser.add_argument("--model_name", type=str, default="ghc2f")
    args = parser.parse_args()

    # ── Step 1: load preprocessed data ──────────────────────────────────────
    print(f"\nLoading: processed/{args.dataset}")
    data = load_preprocessed(f"processed/{args.dataset}")

    df = data["interactions"]  # warm users only
    df_topics = data["user_topics"]
    df_cold = data.get("cold_interactions")
    df_cold_topics = data.get("cold_user_topics")
    meta = data["meta"]

    if df_cold is None:
        print("ERROR: no cold users found.")
        print("Re-run the preprocessor with --hide_users 0.20")
        return

    TOTAL_USERS = int(max(df["userId"].max(), df_cold["userId"].max())) + 1
    TOTAL_ITEMS = int(max(df["itemId"].max(), df_cold["itemId"].max())) + 1

    non_topic = {"userId", "itemId", "timestamp", "rating"}
    topic_cols = [c for c in df_topics.columns if c not in non_topic]
    topics_dim = len(topic_cols)

    print(f"  Warm users : {df['userId'].nunique()}")
    print(f"  Cold users : {df_cold['userId'].nunique()}")
    print(f"  Items      : {TOTAL_ITEMS}")
    print(f"  Topics     : {topics_dim}")

    # ── Step 2: seed everything ──────────────────────────────────────────────
    seed_everything(args.seed)

    # ── Step 3: train/val/test split on warm users ───────────────────────────
    train, val, test = get_loocv_fold_normalized(df, args.fold)
    train_matrix = create_sparse_matrix(train, TOTAL_USERS, TOTAL_ITEMS)

    model = load_model(
        args.model_name,
        TOTAL_USERS,
        TOTAL_ITEMS,
        topics_dim,
        args.embedding_dim,
        args.dropout,
        args.lr,
        device
    )

    # ── Step 5: item global profiles ────────────────────────────────────────
    df_topics_train = df_topics[
        df_topics["itemId"].isin(train["itemId"].unique())
    ].copy()
    item_ids, item_topics, item_mask = prepare_inputs(
        df_topics_train, "itemId", topic_cols
    )
    with torch.no_grad():
        profiles = model.item_profiler(
            item_ids.to(device),
            item_topics.to(device),
            item_mask.to(device),
        ).detach()

    full_i_global = torch.zeros((TOTAL_ITEMS, topics_dim), device=device)
    full_i_global[item_ids] = profiles
    model.item_global_profiles = full_i_global

    # ── Step 6: data loaders ─────────────────────────────────────────────────
    train_loader = DataLoader(
        RankingTrainDataset(train_matrix, df_topics, train),
        batch_size=args.batch_size, shuffle=True,
        collate_fn=train_collate_fn, num_workers=4,
    )
    val_loader = DataLoader(
        RankingTrainDataset(train_matrix, df_topics, val),
        batch_size=args.batch_size, shuffle=False,
        collate_fn=lambda x: loocv_collate_fn(x, train), num_workers=4,
    )

    # ── Step 7: train ────────────────────────────────────────────────────────
    print("\nTraining on warm users...")
    train_model(model, args.epochs, train_loader, val_loader)

    # ── Step 8: cold-start curve evaluation ──────────────────────────────────
    print("\nEvaluating cold-start curve...")
    results = evaluate_cold_start_curve(
        model=model,
        df_cold=df_cold,
        df_cold_topics=df_cold_topics,
        topic_cols=topic_cols,
        total_items=TOTAL_ITEMS,
        k_values=args.k_values,
        at_k=10,
        batch_size=args.batch_size,
        device=device,
    )

    # ── Step 9: save results ─────────────────────────────────────────────────
    df_results = cold_curve_to_dataframe(
        results,
        model_name=model.name,
        dataset=args.dataset,
        seed=args.seed,
    )

    out_path = f"result_cold_users/{model.name}_{args.dataset}_cold_curve_seed_{args.seed}.csv"
    df_results.to_csv(out_path, index=False)

    print(f"\nResults saved → {out_path}")
    print(df_results.T.to_string())

    gc.collect()

    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
