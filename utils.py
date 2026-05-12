
import torch
import numpy as np
import pandas as pd
from ast import Dict, List, Tuple
from torch.utils.data import Dataset, DataLoader


class WarmUserDataset(Dataset):
    """
    Yields one row per warm user.
    Used by both training approaches — what changes is the collate function.
    """

    def __init__(self, user_item_matrix, user_pos_items: Dict[int, List[int]],
                 total_items: int):
        self.matrix = user_item_matrix
        self.user_pos = user_pos_items
        self.users = list(user_pos_items.keys())
        self.total_items = total_items

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int):
        uid = self.users[idx]
        row = torch.from_numpy(
            self.matrix[uid].toarray()
        ).float().squeeze()  # (n_items,)
        pos_items = self.user_pos[uid]
        pos = int(np.random.choice(pos_items)) if pos_items else 0
        return uid, row, pos


class ColdCohortDataset(Dataset):
    """
    Cold-start inference dataset.
    Each sample is one cold user whose profile is built from exactly their
    n natural interactions (no artificial capping — n is the real count).
    """

    def __init__(self, df_cohort: pd.DataFrame, total_items: int):
        self.users = df_cohort["userId"].unique()
        self.total_items = total_items
        self.user_items = (
            df_cohort.groupby("userId")["itemId"].apply(list).to_dict()
        )
        # held-out item: last interaction per user (leave-one-out)
        self.user_target = {
            uid: items[-1]
            for uid, items in self.user_items.items()
        }
        # profile items: everything except the last
        self.user_profile = {
            uid: items[:-1]
            for uid, items in self.user_items.items()
        }

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int):
        uid = int(self.users[idx])
        profile = self.user_profile.get(uid, [])

        # build sparse ratings vector from profile items
        ratings_vec = torch.zeros(self.total_items)
        for item in profile:
            if item < self.total_items:
                ratings_vec[item] = 1.0

        target = self.user_target.get(uid, 0)

        return {
            "user_id": uid,
            "ratings_in": ratings_vec,
            "target_item": int(target),
            "n_profile": len(profile),
        }


def bpr_collate(batch):
    """
    For BPR training: returns (ratings_in, pos_item, neg_item).
    Negative item is sampled uniformly from non-interacted items.
    """
    uids, rows, pos_items = zip(*batch)
    rows = torch.stack(rows)  # (B, n_items)
    pos = torch.tensor(pos_items, dtype=torch.long)

    # sample one negative per user (item not in their profile)
    n_items = rows.shape[1]
    neg = []
    for i, row in enumerate(rows):
        interacted = (row > 0).nonzero(as_tuple=True)[0].tolist()
        interacted_set = set(interacted)
        while True:
            candidate = np.random.randint(0, n_items)
            if candidate not in interacted_set:
                neg.append(candidate)
                break
    neg = torch.tensor(neg, dtype=torch.long)

    return {"ratings_in": rows, "pos_item": pos, "neg_item": neg}


def rating_collate(batch):
    """
    For rating prediction training: returns (ratings_in, target_ratings).
    Target is the same as input — AE reconstructs the full observed vector.
    """
    _, rows, _ = zip(*batch)
    rows = torch.stack(rows)  # (B, n_items)
    return {"ratings_in": rows, "target": rows.clone()}


def cold_collate(batch):
    user_ids = torch.tensor([b["user_id"] for b in batch], dtype=torch.long)
    ratings_in = torch.stack([b["ratings_in"] for b in batch])
    targets = torch.tensor([b["target_item"] for b in batch], dtype=torch.long)
    n_profiles = [b["n_profile"] for b in batch]
    return {
        "user_ids": user_ids,
        "ratings_in": ratings_in,
        "target_item": targets,
        "n_profile": n_profiles,
    }


def stratify_by_n(df: pd.DataFrame, bins: List[int]) -> Dict[str, pd.DataFrame]:
    """
    Groups users by their total natural interaction count.

    Returns a dict  {cohort_label: sub-dataframe}
    where cohort_label is e.g. "n=1", "n=2", "n=3", "n=5", "n>=10".

    All users are kept regardless of how sparse they are.
    The organic count IS the experimental variable.
    """
    user_counts = df.groupby("userId").size().reset_index(name="n_interactions")
    grouped_users_strat = {}

    for n in bins:
        if n == bins[-1]:
            label = f"n>={n}"
            mask = user_counts["n_interactions"] >= n
        else:
            label = f"n={n}"
            mask = user_counts["n_interactions"] == n

        grouped_users = user_counts.loc[mask, "userId"].tolist()

        if len(grouped_users) == 0:
            continue
        grouped_users_strat[label] = df[df["userId"].isin(grouped_users)].copy()
        print(f"  Cohort {label:8s}: {len(grouped_users):5d} users")

    return grouped_users_strat


@torch.no_grad()
def _score_cohort(model: CFAutoEncoder, cohort_loader: DataLoader,
                  device: str) -> Tuple[torch.Tensor, List[int]]:
    """Run the model on a cold cohort, return (scores, target_items)."""
    model.eval()
    all_scores, all_targets = [], []

    for batch in cohort_loader:
        ratings_in = batch["ratings_in"].to(device)
        targets = batch["target_item"].tolist()

        recon, _ = model(ratings_in)
        # mask profile items so they cannot be top-ranked
        recon[ratings_in > 0] = float("-inf")

        all_scores.append(recon.cpu())
        all_targets.extend(targets)

    return torch.cat(all_scores, 0), all_targets


def compute_groc_curve(scores: torch.Tensor, targets: List[int],
                       step: int = 500) -> List[Tuple[float, float]]:
    """
    Global ROC (GROC) curve.
    Ranks ALL (user, item) prediction pairs by score globally,
    then sweeps a threshold — no per-user quota.

    Returns list of (1-specificity, sensitivity) points.
    """
    n_users, n_items = scores.shape
    n_pos = len(targets)  # one positive per user
    n_neg = n_users * n_items - n_pos

    # flatten and sort descending
    flat = scores.view(-1)
    order = flat.argsort(descending=True)

    # build a set of positive (user, item) global indices
    pos_set = set()
    for uid, item in enumerate(targets):
        pos_set.add(uid * n_items + item)

    hits, fps = 0, 0
    points = []
    for rank, idx in enumerate(order.tolist()):
        if idx in pos_set:
            hits += 1
        else:
            fps += 1
        if (rank + 1) % step == 0:
            sensitivity = hits / n_pos if n_pos > 0 else 0.0
            one_minus_spec = fps / n_neg if n_neg > 0 else 0.0
            points.append((one_minus_spec, sensitivity))

    return points


def compute_croc_curve(scores: torch.Tensor, targets: List[int],
                       n_values: List[int]) -> List[Tuple[float, float]]:
    """
    Customer ROC (CROC) curve.
    For each value of n (items recommended per user), every user receives
    exactly n recommendations; then global hit/miss rates are computed.

    Returns list of (1-specificity, sensitivity) points, one per n value.
    """
    n_users, n_items = scores.shape
    n_pos = n_users  # one positive per user
    points = []

    for n in sorted(n_values):
        # top-n items per user
        topn_indices = scores.topk(n, dim=1).indices  # (n_users, n)

        hits = 0
        fps = 0
        for uid, target in enumerate(targets):
            recs = topn_indices[uid].tolist()
            if target in recs:
                hits += 1
                fps += n - 1  # n-1 false positives for this user
            else:
                fps += n  # all n are false positives

        n_neg = n_users * n_items - n_pos
        sensitivity = hits / n_pos if n_pos > 0 else 0.0
        one_minus_spec = fps / n_neg if n_neg > 0 else 0.0
        points.append((one_minus_spec, sensitivity))

    return points

def auc_trapezoid(points: List[Tuple[float, float]]) -> float:
    """Trapezoid AUC from a list of (x, y) curve points."""
    if len(points) < 2:
        return 0.0
    pts = sorted(points, key=lambda p: p[0])
    auc = 0.0
    for i in range(1, len(pts)):
        dx = pts[i][0] - pts[i-1][0]
        dy_avg = (pts[i][1] + pts[i-1][1]) / 2
        auc += dx * dy_avg
    return auc


def evaluate_all_groups(
        model: CFAutoEncoder,
        cohorts: Dict[str, pd.DataFrame],
        total_items: int,
        batch_size: int,
        device: str,
        at_k: int = 10,
        croc_n_values: List[int] = CROC_N_VALUES,
        groc_step: int = 200,
) -> pd.DataFrame:
    """
    Evaluate CROC and GROC for every cohort.
    Returns a tidy DataFrame with one row per (cohort, metric).
    """
    records = []

    for cohort_label, df_cohort in cohorts.items():
        print(f"\n  Evaluating cohort {cohort_label} …")
        ds = ColdCohortDataset(df_cohort, total_items)
        if len(ds) == 0:
            continue

        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            collate_fn=cold_collate, num_workers=2)

        scores, targets = _score_cohort(model, loader, device)

        # HR@k
        metrics = full_ranking_metrics(scores, [[t] for t in targets], at_k)
        hr = metrics["hit_rate"]
        ndcg = metrics.get("ndcg", float("nan"))

        # CROC
        croc_pts = compute_croc_curve(scores, targets, croc_n_values)
        auc_croc = auc_trapezoid(croc_pts)

        # GROC
        groc_pts = compute_groc_curve(scores, targets, step=groc_step)
        auc_groc = auc_trapezoid(groc_pts)

        records.append({
            "cohort": cohort_label,
            "n_users": len(ds),
            f"HR@{at_k}": hr,
            "NDCG": ndcg,
            "AUC_CROC": auc_croc,
            "AUC_GROC": auc_groc,
            # store raw curve points for later plotting
            "_croc_pts": croc_pts,
            "_groc_pts": groc_pts,
        })

        print(f"    HR@{at_k}={hr:.4f}  NDCG={ndcg:.4f}  "
              f"AUC-CROC={auc_croc:.4f}  AUC-GROC={auc_groc:.4f}")

    return pd.DataFrame(records)
