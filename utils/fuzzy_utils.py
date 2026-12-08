import rapidfuzz
import numpy as np
import pandas as pd
from tqdm import tqdm


'''
Exact Match Utils
'''

def pred_exact(mrch_nm, clean_brand_set, raw_brand_map):
    pred_brand = mrch_nm if mrch_nm in clean_brand_set else pd.NA
    pred_brand = raw_brand_map.get(pred_brand, pd.NA)
    pred_score = pd.NA if pd.isna(pred_brand) else 1
    return pred_brand, pred_score

'''
Fuzzy Match Utils
'''

def fuzzy_conf(score, gap, T=0.05):
    return score / (1 + np.exp(-gap / T))

def pred_fuzzy(mrch_nm, brand_set, raw_brand_map, threshold=0.95):
    if not isinstance(mrch_nm, str) or not mrch_nm:
        return pd.NA, pd.NA
    tokens = set(mrch_nm.split())
    # All brands, best first: (brand, score, position in brand_list)
    ranked = rapidfuzz.process.extract(mrch_nm, list(brand_set), scorer=rapidfuzz.fuzz.token_set_ratio, limit=None)
    short_brands = {b for b in brand_set if len(b) <= 3}   # GAP, 3M, BP
    top = [(b, s) for b, s, _ in ranked if b not in short_brands or b in tokens][:2]
    if not top:
        return pd.NA, pd.NA
    pred_brand, best = top[0]
    pred_brand = raw_brand_map.get(pred_brand, pd.NA)
    second = top[1][1] if len(top) > 1 else 0
    conf = fuzzy_conf(best / 100, (best - second) / 100)
    if conf < threshold:
        return pd.NA, pd.NA
    return pred_brand, conf