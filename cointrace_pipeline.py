"""
CoinTrace: Unsupervised & Self-Supervised Illicit Bitcoin Transaction Detection Pipeline
======================================================================================
End-to-end pipeline operating on the Elliptic Data Set.
Combines graph feature engineering, label-free preprocessing, PCA/Autoencoder representations,
unsupervised clustering (K-Means, GMM, HDBSCAN), rigorous temporal transfer testing (steps 1-34 -> 35-49),
rolling-horizon validation, and actionable risk prioritization for unlabelled transactions.
"""

import os
import sys
import glob
import time
import random
import argparse
import warnings
from typing import Dict, List, Tuple, Any

# Ensure reproducible GPU workspace configuration if PyTorch is used
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

from scipy.stats import skew
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    QuantileTransformer,
    FunctionTransformer,
)
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans, KMeans, HDBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

# Optional PyTorch for Deep Autoencoder
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Optional UMAP
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

# Optional kagglehub
try:
    import kagglehub
    KAGGLEHUB_AVAILABLE = True
except ImportError:
    KAGGLEHUB_AVAILABLE = False


# ==============================================================================
# 1. GLOBAL CONFIGURATION & SEEDS
# ==============================================================================
SEED = 42
TRAIN_MAX_STEP = 34  # Split: 1-34 for model fitting, 35-49 for temporal out-of-time evaluation
MIN_LAB = 30         # Minimum labelled nodes for enriched cluster evaluation
MIN_LIFT = 2.0       # Minimum lift over base rate to qualify as enriched cluster

random.seed(SEED)
np.random.seed(SEED)
if TORCH_AVAILABLE:
    torch.manual_seed(SEED)

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 25)
pd.set_option("display.width", 1000)


# ==============================================================================
# 2. DATA INGESTION & GRAPH DEGREE EXTRACTION
# ==============================================================================
def load_elliptic_data(data_dir: str = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Downloads or locates the Elliptic data set and returns the merged features + labels
    dataframe alongside the directed edgelist dataframe.
    """
    if data_dir is None or not os.path.exists(data_dir):
        if KAGGLEHUB_AVAILABLE:
            print("[INFO] Downloading Elliptic Data Set via kagglehub...")
            data_dir = kagglehub.dataset_download("ellipticco/elliptic-data-set")
            print(f"[INFO] Downloaded to: {data_dir}")
        else:
            raise FileNotFoundError(
                "Data directory not specified and 'kagglehub' package is not installed. "
                "Provide --data-dir pointing to the directory containing elliptic CSVs."
            )

    def find_csv(pattern: str) -> str:
        matches = glob.glob(os.path.join(data_dir, "**", pattern), recursive=True)
        if not matches:
            raise FileNotFoundError(f"Cannot find {pattern} in {data_dir}")
        return matches[0]

    features_path = find_csv("elliptic_txs_features.csv")
    classes_path = find_csv("elliptic_txs_classes.csv")
    edgelist_path = find_csv("elliptic_txs_edgelist.csv")

    print(f"[INFO] Features file: {features_path} ({round(os.path.getsize(features_path)/1e6, 1)} MB)")
    print(f"[INFO] Classes file:  {classes_path} ({round(os.path.getsize(classes_path)/1e6, 1)} MB)")
    print(f"[INFO] Edges file:    {edgelist_path} ({round(os.path.getsize(edgelist_path)/1e6, 1)} MB)")

    feat_cols = ["txId", "time_step"] + [f"f{i}" for i in range(1, 166)]
    features = pd.read_csv(features_path, header=None, names=feat_cols)
    classes = pd.read_csv(classes_path, dtype=str)
    edges = pd.read_csv(edgelist_path)

    # Label encoding: 1 = illicit (1), 2 = licit (0), unknown = -1
    label_map = {"1": 1, "2": 0, "unknown": -1}
    classes["label"] = classes["class"].map(label_map)
    classes["label_name"] = classes["label"].map({1: "illicit", 0: "licit", -1: "unknown"})
    classes["txId"] = classes["txId"].astype(features["txId"].dtype)

    df = features.merge(classes[["txId", "label", "label_name"]], on="txId", how="left")
    edges.columns = ["src", "dst"]

    # Graph basic degrees
    out_deg = edges["src"].value_counts()
    in_deg = edges["dst"].value_counts()
    df["out_degree"] = df["txId"].map(out_deg).fillna(0).astype(int)
    df["in_degree"] = df["txId"].map(in_deg).fillna(0).astype(int)
    df["total_degree"] = df["in_degree"] + df["out_degree"]

    print(f"[INFO] Loaded {len(df):,} transactions across {df['time_step'].nunique()} time steps.")
    print(f"[INFO] Total edges: {len(edges):,}.")
    return df, edges


# ==============================================================================
# 3. GRAPH TOPOLOGY FEATURE ENGINEERING
# ==============================================================================
def add_graph_features(df: pd.DataFrame, edges: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Computes per-timestep PageRank and 1-hop topological neighbor degree statistics.
    All features are strictly label-agnostic.
    """
    print("[INFO] Computing per-timestep PageRank and topological graph metrics...")
    ts = df.set_index("txId")["time_step"]
    edges_ts = edges.assign(step=edges["src"].map(ts).values)
    
    pr = {}
    for step, e in edges_ts.groupby("step"):
        if pd.isna(step):
            continue
        G = nx.from_pandas_edgelist(e, "src", "dst", create_using=nx.DiGraph)
        p = nx.pagerank(G, alpha=0.85, max_iter=200)
        n = G.number_of_nodes()
        # Scale such that 1.0 represents average importance within the timestep
        pr.update({k: v * n for k, v in p.items()})
    
    df["pagerank"] = df["txId"].map(pr).fillna(0.0)

    # Predecessor and successor degree statistics
    deg = df.set_index("txId")["total_degree"]
    e = edges.assign(
        src_deg=edges["src"].map(deg).values,
        dst_deg=edges["dst"].map(deg).values
    )
    df["nbr_in_deg_mean"] = df["txId"].map(e.groupby("dst")["src_deg"].mean()).fillna(0.0)
    df["nbr_out_deg_mean"] = df["txId"].map(e.groupby("src")["dst_deg"].mean()).fillna(0.0)

    df["is_source"] = (df["in_degree"] == 0).astype(int)
    df["is_sink"] = (df["out_degree"] == 0).astype(int)

    graph_cols = [
        "in_degree", "out_degree", "total_degree", "pagerank",
        "nbr_in_deg_mean", "nbr_out_deg_mean", "is_source", "is_sink"
    ]
    return df, graph_cols


# ==============================================================================
# 4. PREPROCESSING & DIMENSIONALITY REDUCTION (PCA)
# ==============================================================================
def _signed_log(X: np.ndarray) -> np.ndarray:
    return np.sign(X) * np.log1p(np.abs(X))


def _clip(X: np.ndarray, lim: float = 5.0) -> np.ndarray:
    return np.clip(X, -lim, lim)


def make_preprocessor(method: str = "slog_std") -> Pipeline:
    """Builds a scikit-learn preprocessing pipeline."""
    if method == "slog_std":
        steps = [
            ("slog", FunctionTransformer(_signed_log)),
            ("scale", StandardScaler()),
            ("clip", FunctionTransformer(_clip)),
        ]
    elif method == "robust":
        steps = [
            ("scale", RobustScaler()),
            ("clip", FunctionTransformer(_clip)),
        ]
    elif method == "quantile":
        steps = [
            ("q", QuantileTransformer(
                output_distribution="normal",
                n_quantiles=1000,
                subsample=100_000,
                random_state=SEED,
            ))
        ]
    else:
        raise ValueError(f"Unknown preprocessing method: {method}")
    return Pipeline(steps)


def preprocess_features(
    df: pd.DataFrame,
    cols: List[str],
    method: str = "slog_std",
    fit_mask: np.ndarray = None
) -> Tuple[np.ndarray, Pipeline]:
    """Fit preprocessor strictly on fit_mask, then transform all records."""
    X = df[cols].to_numpy(dtype=np.float32)
    if fit_mask is None:
        fit_mask = np.ones(len(df), dtype=bool)
    prep = make_preprocessor(method).fit(X[fit_mask])
    return prep.transform(X).astype(np.float32), prep


def compute_pca_representations(
    df: pd.DataFrame,
    feature_sets: Dict[str, List[str]],
    train_mask: np.ndarray,
    variance_threshold: float = 0.95
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, PCA]]:
    """Generates standardized features and PCA representations for candidate feature sets."""
    X_scaled = {}
    X_pca = {}
    pca_models = {}

    print("\n[INFO] Running PCA across candidate feature spaces...")
    for name, cols in feature_sets.items():
        Xs, _ = preprocess_features(df, cols, method="slog_std", fit_mask=train_mask)
        pca = PCA(svd_solver="full", random_state=SEED).fit(Xs[train_mask])
        cum = np.cumsum(pca.explained_variance_ratio_)
        k_target = int(np.searchsorted(cum, variance_threshold)) + 1

        X_scaled[name] = Xs
        X_pca[name] = pca.transform(Xs)[:, :k_target].astype(np.float32)
        pca_models[name] = pca

        print(f"  Feature Set '{name}': {len(cols)} raw features -> {k_target} PCs retain {variance_threshold*100:.0f}% variance.")

    return X_scaled, X_pca, pca_models


# ==============================================================================
# 5. EXTERNAL VALIDATION & TEMPORAL TRANSFER METRICS
# ==============================================================================
def evaluate_clustering(
    df: pd.DataFrame,
    cluster_labels: np.ndarray,
    model_name: str,
    train_mask: np.ndarray,
    min_labelled: int = MIN_LAB,
    min_lift: float = MIN_LIFT,
    show_table: bool = False
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Evaluates cluster utility via external ground truth labels on labelled nodes only.
    Labels are never used in training/clustering.
    """
    y = df["label"].values
    periods = {"train (1-34)": train_mask, "later (35-49)": ~train_mask}
    summary, tables = [], {}

    for pname, pmask in periods.items():
        d = pd.DataFrame({"cluster": cluster_labels[pmask], "label": y[pmask]})
        ct = pd.crosstab(d["cluster"], d["label"]).reindex(columns=[-1, 0, 1], fill_value=0)
        ct.columns = ["n_unknown", "n_licit", "n_illicit"]
        ct["n_total"] = ct.sum(axis=1)
        ct["n_labelled"] = ct["n_licit"] + ct["n_illicit"]
        base = ct["n_illicit"].sum() / ct["n_labelled"].sum()
        ct["illicit_rate"] = ct["n_illicit"] / ct["n_labelled"].replace(0, np.nan)
        ct["lift"] = ct["illicit_rate"] / base
        tables[pname] = ct

        m = (d["label"] != -1).values
        yy, cc = d.loc[m, "label"].values, d.loc[m, "cluster"].values
        enr = ct[(ct["n_labelled"] >= min_labelled) & (ct["lift"] >= min_lift)]

        summary.append({
            "model": model_name,
            "period": pname,
            "n_clusters": int((ct.index != -1).sum()),
            "base_rate": round(base, 4),
            "ARI": round(adjusted_rand_score(yy, cc), 4),
            "NMI": round(normalized_mutual_info_score(yy, cc), 4),
            "purity": round(ct[["n_licit", "n_illicit"]].max(axis=1).sum() / ct["n_labelled"].sum(), 4),
            "enriched_k": len(enr),
            "illicit_captured": round(enr["n_illicit"].sum() / ct["n_illicit"].sum(), 3) if ct["n_illicit"].sum() > 0 else 0.0,
            "labelled_covered": round(enr["n_labelled"].sum() / ct["n_labelled"].sum(), 3) if ct["n_labelled"].sum() > 0 else 0.0,
        })

    summary_df = pd.DataFrame(summary)
    if show_table:
        print(f"\n--- {model_name} Top Clusters (Training Period Steps 1-34) ---")
        t = tables["train (1-34)"].sort_values("lift", ascending=False)
        print(t[t["n_labelled"] >= min_labelled].head(10).round(3).to_string())

    return summary_df, tables


def temporal_transfer_test(
    df: pd.DataFrame,
    labels: np.ndarray,
    model_name: str,
    train_mask: np.ndarray,
    min_labelled: int = MIN_LAB,
    min_lift: float = MIN_LIFT
) -> Dict[str, Any]:
    """
    Selects enriched clusters solely from TRAINING period (steps 1-34) labels,
    then evaluates their predictive transfer on UNSEEN LATER period (steps 35-49).
    """
    y = df["label"].values
    tr = train_mask & (y != -1)
    la = (~train_mask) & (y != -1)
    base_tr = (y[tr] == 1).mean()
    base_la = (y[la] == 1).mean()

    ct = pd.crosstab(labels[tr], y[tr]).reindex(columns=[0, 1], fill_value=0)
    n = ct.sum(axis=1)
    lift = (ct[1] / n) / base_tr
    chosen = lift[(n >= min_labelled) & (lift >= min_lift)].index.tolist()

    in_c = np.isin(labels, chosen)
    ill_later = (y[la] == 1).sum()
    hit = in_c[la]

    later_captured = round(((y[la] == 1) & hit).sum() / ill_later, 3) if ill_later > 0 else 0.0
    later_covered = round(hit.mean(), 3)
    later_rate = round((y[la][hit] == 1).mean(), 3) if hit.any() else np.nan
    later_lift = round(later_rate / base_la, 2) if (hit.any() and base_la > 0) else np.nan

    return {
        "model": model_name,
        "chosen_clusters": chosen,
        "n_chosen": len(chosen),
        "later_illicit_captured": later_captured,
        "later_labelled_covered": later_covered,
        "later_illicit_rate": later_rate,
        "later_base_rate": round(base_la, 4),
        "later_lift": later_lift,
    }


def later_lift_without_top(df: pd.DataFrame, labels: np.ndarray, chosen: List[int], train_mask: np.ndarray) -> Dict[str, Any]:
    """Tests if performance rests on a single cluster or is diversified."""
    if not chosen:
        return {}
    y = df["label"].values
    la = (~train_mask) & (y != -1)
    base = (y[la] == 1).mean()
    ill = {c: int(((labels == c) & la & (y == 1)).sum()) for c in chosen}
    top = max(ill, key=ill.get)
    rest = [c for c in chosen if c != top]
    m = la & np.isin(labels, rest)
    total_ill = max(sum(ill.values()), 1)
    return {
        "top_cluster": top,
        "top_share_of_chosen_illicit": round(ill[top] / total_ill, 3),
        "lift_without_top": round((y[m] == 1).mean() / base, 2) if (m.any() and base > 0) else np.nan,
    }


# ==============================================================================
# 6. HDBSCAN CLUSTERING WITH NEAREST-NEIGHBOR EXTRAPOLATION
# ==============================================================================
def run_hdbscan_pipeline(
    X: np.ndarray,
    train_mask: np.ndarray,
    subsample_size: int = 25_000,
    seed: int = SEED
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Fits HDBSCAN on a training subsample and projects to the full dataset using
    a distance-thresholded nearest neighbor search (99th percentile of core spacing).
    """
    rng = np.random.default_rng(seed)
    tr_indices = np.where(train_mask)[0]
    sub = rng.choice(tr_indices, min(subsample_size, len(tr_indices)), replace=False)

    configs = [(100, 10), (200, 10), (400, 20)]
    fits = {}
    cfg_rows = []

    for mcs, ms in configs:
        h = HDBSCAN(min_cluster_size=mcs, min_samples=ms).fit(X[sub])
        fits[(mcs, ms)] = h
        lab = h.labels_
        n_cl = len(set(lab)) - (1 if -1 in lab else 0)
        noise = (lab == -1).mean()
        cfg_rows.append({"min_cluster_size": mcs, "min_samples": ms, "n_clusters": n_cl, "noise_share": round(noise, 3)})

    cfg_table = pd.DataFrame(cfg_rows)
    # Selection rule: 5-30 clusters and <= 50% noise; lowest noise wins
    ok = cfg_table[(cfg_table["n_clusters"].between(5, 30)) & (cfg_table["noise_share"] <= 0.5)]
    if len(ok) == 0:
        best_cfg = cfg_table.sort_values("noise_share").iloc[0]
    else:
        best_cfg = ok.sort_values(["noise_share", "min_cluster_size"], ascending=[True, False]).iloc[0]

    mcs, ms = int(best_cfg["min_cluster_size"]), int(best_cfg["min_samples"])
    h = fits[(mcs, ms)]

    # Nearest neighbor assignment for all records outside the core
    core_mask = h.labels_ != -1
    core, core_lab = sub[core_mask], h.labels_[core_mask]
    nn = NearestNeighbors(n_neighbors=2).fit(X[core])
    cap = np.percentile(nn.kneighbors(X[core])[0][:, 1], 99)

    d, idx = nn.kneighbors(X, n_neighbors=1)
    full_labels = np.where(d[:, 0] <= cap, core_lab[idx[:, 0]], -1).astype(int)
    full_labels[sub] = h.labels_

    return full_labels, (mcs, ms)


# ==============================================================================
# 7. DEEP AUTOENCODER (PYTORCH)
# ==============================================================================
if TORCH_AVAILABLE:
    class TransactionAutoencoder(nn.Module):
        def __init__(self, d_in: int, d_lat: int = 16):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Linear(d_in, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, d_lat),
            )
            self.dec = nn.Sequential(
                nn.Linear(d_lat, 32),
                nn.ReLU(),
                nn.Linear(32, 64),
                nn.ReLU(),
                nn.Linear(64, d_in),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dec(self.enc(x))

    def train_autoencoder(
        Xtr: np.ndarray,
        d_lat: int = 16,
        epochs: int = 30,
        bs: int = 512,
        lr: float = 1e-3,
        seed: int = SEED,
        device: str = "cpu"
    ) -> Tuple[TransactionAutoencoder, float]:
        """Trains the MLP Autoencoder on training period rows only with 10% validation early stopping."""
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(Xtr), generator=g).numpy()
        n_val = len(Xtr) // 10

        Xv = torch.tensor(Xtr[perm[:n_val]], dtype=torch.float32).to(device)
        Xf = torch.tensor(Xtr[perm[n_val:]], dtype=torch.float32)

        model = TransactionAutoencoder(Xtr.shape[1], d_lat).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        best_val, best_state, bad = np.inf, None, 0
        patience = 5

        for ep in range(epochs):
            model.train()
            order = torch.randperm(len(Xf), generator=g)
            for s in range(0, len(Xf), bs):
                xb = Xf[order[s:s + bs]].to(device)
                loss = ((model(xb) - xb) ** 2).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_loss = ((model(Xv) - Xv) ** 2).mean().item()

            if val_loss < best_val - 1e-5:
                best_val = val_loss
                bad = 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return model, best_val

    def get_autoencoder_embeddings(model: TransactionAutoencoder, X: np.ndarray, device: str = "cpu", bs: int = 20_000) -> np.ndarray:
        """Extracts latent embeddings for all transactions in batches."""
        model.eval()
        embeddings = []
        with torch.no_grad():
            for s in range(0, len(X), bs):
                xb = torch.tensor(X[s:s + bs], dtype=torch.float32).to(device)
                embeddings.append(model.enc(xb).cpu().numpy())
        return np.vstack(embeddings).astype(np.float32)


# ==============================================================================
# 8. ROLLING HORIZON TEMPORAL DRIFT EVALUATION
# ==============================================================================
def run_rolling_evaluation(df: pd.DataFrame, local_cols: List[str], cutoffs: List[int] = [20, 27, 34, 41]) -> pd.DataFrame:
    """
    Evaluates model resilience across continuous market shifts using walk-forward cutoffs.
    Simulates operational retraining and forward evaluation.
    """
    print("\n[INFO] Running Rolling Window Temporal Validation...")
    steps = df["time_step"].values
    y = df["label"].values
    Xraw = df[local_cols].to_numpy(dtype=np.float32)
    rows = []

    for T in cutoffs:
        trm = steps <= T
        tem = (steps > T) & (steps <= T + 7)

        # Preprocess strictly on training horizon
        prep = make_preprocessor("slog_std").fit(Xraw[trm])
        Xs = prep.transform(Xraw).astype(np.float32)

        # PCA fit on training horizon
        pca = PCA(n_components=0.95, svd_solver="full", random_state=SEED).fit(Xs[trm])
        Xp = pca.transform(Xs).astype(np.float32)

        # Fit models
        labs = {}
        labs["KMeans"] = KMeans(n_clusters=10, n_init=5, random_state=SEED).fit(Xp[trm]).predict(Xp)
        
        # Subsample for HDBSCAN
        tr_idx = np.where(trm)[0]
        rng = np.random.default_rng(SEED)
        s25 = rng.choice(tr_idx, min(25_000, len(tr_idx)), replace=False)
        h = HDBSCAN(min_cluster_size=200, min_samples=10).fit(Xp[s25])
        cm = h.labels_ != -1
        core, cl = s25[cm], h.labels_[cm]
        nn = NearestNeighbors(n_neighbors=2).fit(Xp[core])
        cap = np.percentile(nn.kneighbors(Xp[core])[0][:, 1], 99)
        d, i = nn.kneighbors(Xp, n_neighbors=1)
        hdb_lab = np.where(d[:, 0] <= cap, cl[i[:, 0]], -1).astype(int)
        hdb_lab[s25] = h.labels_
        labs["HDBSCAN"] = hdb_lab

        # Evaluate transfer for each model
        for mname, lab in labs.items():
            tr = trm & (y != -1)
            te = tem & (y != -1)
            base_tr = (y[tr] == 1).mean()
            base_te = (y[te] == 1).mean()

            ct = pd.crosstab(lab[tr], y[tr]).reindex(columns=[0, 1], fill_value=0)
            n = ct.sum(axis=1)
            lift = (ct[1] / n) / base_tr
            chosen = lift[(n >= MIN_LAB) & (lift >= MIN_LIFT)].index.tolist()

            r = {"train_to": T, "test": f"{T+1}-{T+7}", "model": mname, "n_chosen": len(chosen), "test_base_rate": round(base_te, 4)}
            if chosen:
                hit = np.isin(lab, chosen)
                h_te = hit[te]
                r["captured"] = round(((y[te] == 1) & h_te).sum() / (y[te] == 1).sum(), 3)
                r["covered"] = round(h_te.mean(), 3)
                r["lift"] = round((y[te][h_te] == 1).mean() / base_te, 2)
                per = {c: int(((lab == c) & te & (y == 1)).sum()) for c in chosen}
                top = max(per, key=per.get)
                m_rest = te & np.isin(lab, [c for c in chosen if c != top])
                r["lift_wo_top"] = round((y[m_rest] == 1).mean() / base_te, 2) if m_rest.any() else np.nan
            else:
                r.update({"captured": 0.0, "covered": 0.0, "lift": np.nan, "lift_wo_top": np.nan})
            rows.append(r)

    roll_df = pd.DataFrame(rows)
    return roll_df


# ==============================================================================
# 9. PRIORITY FLAGGING FOR UNLABELLED TRANSACTIONS
# ==============================================================================
def flag_unlabelled_transactions(
    df: pd.DataFrame,
    hdb_labels: np.ndarray,
    train_mask: np.ndarray,
    output_csv: str = "flagged_unlabelled_nodes.csv"
) -> pd.DataFrame:
    """
    Identifies high-risk unlabelled transactions from reliable clusters (Tier A) in steps 35-49,
    and assigns investigation priority based on local time-step empirical support.
    """
    print("\n[INFO] Ranking clusters and flagging unlabelled transactions...")
    y = df["label"].values
    tr = train_mask & (y != -1)
    la = (~train_mask) & (y != -1)

    # Calculate train and later stats for all clusters
    clusters = np.unique(hdb_labels)
    cluster_stats = []
    for c in clusters:
        if c == -1:
            continue
        lm_tr = tr & (hdb_labels == c)
        lm_la = la & (hdb_labels == c)
        cluster_stats.append({
            "cluster": c,
            "train_labelled": int(lm_tr.sum()),
            "train_rate": round((y[lm_tr] == 1).mean(), 3) if lm_tr.any() else 0.0,
            "later_labelled": int(lm_la.sum()),
            "later_rate": round((y[lm_la] == 1).mean(), 3) if lm_la.any() else 0.0,
            "unknown_nodes": int(((hdb_labels == c) & (y == -1)).sum())
        })

    rank = pd.DataFrame(cluster_stats)
    rank["tier"] = np.where(
        (rank["later_labelled"] >= 100) & (rank["later_rate"] >= 0.13), "A: held up",
        np.where(rank["later_rate"] >= 0.13, "B: held, thin evidence", "C: did not hold")
    )
    print("\n--- Cluster Reliability Ranking ---")
    print(rank.sort_values("later_rate", ascending=False).head(8).to_string(index=False))

    tier_a_clusters = rank.loc[rank["tier"].str.startswith("A"), "cluster"].tolist()
    if not tier_a_clusters:
        tier_a_clusters = rank.sort_values("later_rate", ascending=False)["cluster"].head(2).tolist()

    # Calculate time-step specific empirical support
    lab_df = pd.DataFrame({"cluster": hdb_labels, "time_step": df["time_step"].values, "y": y})
    lab_df = lab_df[lab_df["y"] != -1]
    ev = lab_df.groupby(["cluster", "time_step"])["y"].agg(step_rate="mean", step_n="size").reset_index()

    flag = df[(hdb_labels != -1) & np.isin(hdb_labels, tier_a_clusters) & (y == -1) & (~train_mask)][["txId", "time_step"]].copy()
    flag["cluster"] = hdb_labels[flag.index]
    flag = flag.merge(ev, on=["cluster", "time_step"], how="left")
    flag["step_n"] = flag["step_n"].fillna(0)

    flag["support"] = np.where(
        flag["step_n"] < 20, "no label evidence in this step",
        np.where(flag["step_rate"] >= 0.13, "step rate >= 0.13", "step rate < 0.13")
    )
    flag["priority"] = np.where(
        flag["support"] != "step rate >= 0.13", "low",
        np.where(flag["cluster"] == tier_a_clusters[0], "high", "medium")
    )

    flag.to_csv(output_csv, index=False)
    print(f"\n[INFO] Successfully flagged {len(flag):,} unlabelled transactions to: {output_csv}")
    print("Priority breakdown:")
    print(flag["priority"].value_counts().to_string())
    return flag


# ==============================================================================
# 10. MAIN EXECUTION PIPELINE
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="CoinTrace: Unsupervised Bitcoin Anomaly Detection")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to directory containing Elliptic dataset CSVs")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for saved artifacts and charts")
    parser.add_argument("--skip-ae", action="store_true", help="Skip deep autoencoder training")
    parser.add_argument("--skip-rolling", action="store_true", help="Skip walk-forward rolling window validation")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 80)
    print(" CoinTrace: Unsupervised Elliptic Bitcoin Anomaly Detection Pipeline")
    print("=" * 80)

    # 1. Load Data
    df, edges = load_elliptic_data(args.data_dir)

    # 2. Add Graph Features
    df, graph_cols = add_graph_features(df, edges)

    # Feature column groupings
    local_cols = [f"f{i}" for i in range(1, 94)]
    agg_cols = [f"f{i}" for i in range(94, 166)]
    all_cols = local_cols + agg_cols

    feature_sets = {
        "A_local": local_cols,
        "B_local+agg": all_cols,
        "C_local+agg+graph": all_cols + graph_cols,
    }

    train_mask = (df["time_step"] <= TRAIN_MAX_STEP).values

    # 3. PCA Representations
    X_scaled, X_pca, pca_models = compute_pca_representations(df, feature_sets, train_mask)

    # 4. K-Means Benchmark on PCA
    print("\n[INFO] Evaluating K-Means (k=10) on candidate feature spaces...")
    km_summaries = []
    for name in feature_sets:
        km = KMeans(n_clusters=10, n_init=10, random_state=SEED).fit(X_pca[name][train_mask])
        km_lab = km.predict(X_pca[name]).astype(int)
        s, _ = evaluate_clustering(df, km_lab, f"KMeans-{name}", train_mask)
        km_summaries.append(s)
    print(pd.concat(km_summaries, ignore_index=True).to_string(index=False))

    # 5. Primary HDBSCAN Model on A_local
    print("\n[INFO] Fitting HDBSCAN on PCA-reduced local features (A_local)...")
    hdb_labels, (mcs, ms) = run_hdbscan_pipeline(X_pca["A_local"], train_mask, subsample_size=25_000)
    s_hdb, _ = evaluate_clustering(df, hdb_labels, f"HDBSCAN-A_local(mcs={mcs},ms={ms})", train_mask, show_table=True)
    print(s_hdb.to_string(index=False))

    tt_hdb = temporal_transfer_test(df, hdb_labels, "HDBSCAN-A_local", train_mask)
    print("\nTemporal Transfer Test (HDBSCAN):")
    print(pd.DataFrame([tt_hdb]).to_string(index=False))

    lwt = later_lift_without_top(df, hdb_labels, tt_hdb["chosen_clusters"], train_mask)
    print("Resilience check without strongest cluster:", lwt)

    # 6. Deep Autoencoder (Optional)
    if not args.skip_ae and TORCH_AVAILABLE:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n[INFO] Training Deep Autoencoder on device: {device}...")
        ae_model, val_loss = train_autoencoder(X_scaled["A_local"][train_mask], device=device)
        Z_ae = get_autoencoder_embeddings(ae_model, X_scaled["A_local"], device=device)
        print(f"[INFO] Autoencoder trained with validation MSE: {val_loss:.4f}")

        ae_hdb_labels, _ = run_hdbscan_pipeline(Z_ae, train_mask, subsample_size=25_000)
        s_ae, _ = evaluate_clustering(df, ae_hdb_labels, "AE+HDBSCAN", train_mask, show_table=True)
        print(s_ae.to_string(index=False))

    # 7. Rolling Evaluation (Optional)
    if not args.skip_rolling:
        roll_df = run_rolling_evaluation(df, local_cols)
        print("\n--- Rolling Temporal Horizon Validation ---")
        print(roll_df.to_string(index=False))
        roll_df.to_csv(os.path.join(args.output_dir, "rolling_validation.csv"), index=False)

    # 8. Flag Unlabelled Transactions
    flag_csv_path = os.path.join(args.output_dir, "flagged_unlabelled_nodes.csv")
    flag_unlabelled_transactions(df, hdb_labels, train_mask, output_csv=flag_csv_path)

    print("\n" + "=" * 80)
    print(" [DONE] CoinTrace pipeline execution finished successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
