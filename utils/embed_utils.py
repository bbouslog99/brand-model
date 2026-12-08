import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from utils.fuzzy_utils import fuzzy_conf


def embed(model, texts, batch_size=1024):
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True).astype(np.float32)


def build_centroids(X, B, rows, labels, brands, brand_weight=1.0):
    brands = pd.Index(brands)
    if not brands.is_unique:
        raise ValueError(f'brands must be unique; duplicated: {list(brands[brands.duplicated()].unique()[:5])}')
    idx = brands.get_indexer(labels)   # -1 = no brand / not on the list
    keep = idx >= 0
    onehot = sparse.csr_matrix((np.ones(keep.sum(), dtype=np.float32), (idx[keep], np.asarray(rows)[keep])),
                               shape=(len(brands), X.shape[0]))
    return normalize(onehot @ X + brand_weight * B)


def pred_embed(x, C, brands, threshold=0.95, T=0.05):
    sims = x @ C.T
    sims = np.asarray(sims.toarray() if sparse.issparse(sims) else sims).ravel()   # cosine similarity to every brand
    second_i, best_i = np.argsort(sims)[-2:]
    best, second = sims[best_i], sims[second_i]
    conf = fuzzy_conf(best, best - second, T)
    if conf < threshold:
        return pd.NA, pd.NA
    return (brands.iloc[best_i] if hasattr(brands, 'iloc') else brands[best_i]), conf
