"""Datasets, augmentation and patient-level splits (proposal §3.4)."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


# ---------------------------------------------------------------- splits
def _group_split(df: pd.DataFrame, frac: float, seed: int):
    """Patient-level split keeping the class balance; returns (rest, held_out ~frac)."""
    n_splits = max(2, int(round(1 / frac)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, held_idx = next(sgkf.split(df, df["label"], groups=df["patient_id"]))
    return df.iloc[rest_idx].reset_index(drop=True), df.iloc[held_idx].reset_index(drop=True)


def cbis_splits(meta: pd.DataFrame, seed: int = 42, val_frac: float = 0.15):
    """Official CBIS-DDSM test set kept for final evaluation; train patients -> 85% train / 15% val."""
    test = meta[meta["split"] == "test"].reset_index(drop=True)
    train, val = _group_split(meta[meta["split"] == "train"].reset_index(drop=True), val_frac, seed)
    return train, val, test


def local_splits(meta: pd.DataFrame, seed: int = 42, val_frac_of_pool: float = 0.2):
    """Local data split 50/50 by patient into adaptation pool and local test set.
    A small part of the pool is held out as local validation (used for the Youden threshold and
    for the rule 'keep the original weights if fine-tuning makes local validation worse')."""
    pool, test = _group_split(meta.reset_index(drop=True), 0.5, seed)
    pool, val = _group_split(pool, val_frac_of_pool, seed)
    return pool, val, test


def patient_subset(df: pd.DataFrame, frac: float, seed: int):
    """Random subset of patients (all their images) covering ~frac of the pool."""
    pats = df["patient_id"].drop_duplicates().sample(frac=1.0, random_state=seed).tolist()
    keep = set(pats[:max(1, int(round(frac * len(pats))))])
    return df[df["patient_id"].isin(keep)].reset_index(drop=True)


# ---------------------------------------------------------------- augmentation
def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random flips, rotation, zoom, brightness and contrast (proposal §3.4)."""
    h, w = img.shape
    if rng.random() < 0.5:
        img = cv2.flip(img, 0)
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    angle, zoom = rng.uniform(-15, 15), rng.uniform(0.9, 1.15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, zoom)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    alpha, beta = rng.uniform(0.85, 1.15), rng.uniform(-20, 20)  # contrast, brightness
    return np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- dataset
def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = np.repeat(img[None].astype(np.float32) / 255.0, 3, axis=0)
    return torch.from_numpy((x - MEAN) / STD)


class MammoDataset(Dataset):
    """Reads preprocessed 8-bit PNGs (from prepare_cbis / prepare_local)."""

    def __init__(self, df: pd.DataFrame, augment_data: bool = False, size: int | None = None, seed: int = 0):
        self.df, self.aug, self.size = df.reset_index(drop=True), augment_data, size
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.df)

    def load(self, i):
        img = cv2.imread(self.df.loc[i, "image_path"], cv2.IMREAD_GRAYSCALE)
        if self.size and img.shape[0] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return img

    def __getitem__(self, i):
        img = self.load(i)
        if self.aug:
            img = augment(img, self.rng)
        return to_tensor(img), torch.tensor(float(self.df.loc[i, "label"]))


def make_loader(df, train: bool, batch_size: int, size=None, seed=0, workers=2):
    return DataLoader(MammoDataset(df, augment_data=train, size=size, seed=seed), batch_size=batch_size,
                      shuffle=train, num_workers=workers, drop_last=False)


def pos_weight(df: pd.DataFrame) -> float:
    """Class weight for the malignant class = n_benign / n_malignant."""
    n1 = int((df["label"] == 1).sum())
    return float((df["label"] == 0).sum()) / max(n1, 1)
