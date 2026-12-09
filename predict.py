#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""O1 爆品早知道 —— 可提交的起步方案（predict.py）

用法（与官方接口完全一致）：
    python3 predict.py --data-dir <数据目录> --out submission.csv

设计要点
  1. 只用 --data-dir 内的文件，不联网、不读其它路径；只依赖 pandas/numpy/scipy/sklearn/lightgbm。
  2. 严格时间截止：shop_hist_monthly / category_trend 只命中"商品上架批次"那一行
     （该行口径 = 进入该批次之前），不做任何跨批次 shift，因此不可能用到未来信息。
  3. 排序与决策分离：
     - score    = 多分类概率的期望增益 / 15 ∈ [0,1]（进 NDCG）
     - decision = 按 cost_matrix 的期望代价取小（进决策分，能在地板之上拿到增量）
  4. 确定性：固定 seed / num_threads=1 / deterministic=True；同一输入两次运行逐字节相同。
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

SEED = 42
TIERS = ["S", "A", "B", "C", "D"]          # 索引顺序，与标签编码一致
GAIN = np.array([15.0, 7.0, 3.0, 1.0, 0.0])
TIER2I = {"S": 0, "A": 1, "B": 2, "C": 3, "D": 4}
# cost_matrix 默认值（文件缺失时兜底，与随包 cost_matrix.csv 一致）
COST_ALLOW = np.array([0.0, 0.0, 2.0, 3.0, 4.0])   # S A B C D 判放行的代价
COST_REJECT = np.array([12.0, 8.0, 2.0, 0.0, 0.0])  # S A B C D 判驳回的代价
# 放行侧偏置：代价表本身对"错杀"罚 3~4 倍，而模型概率普遍偏保守（低估 S/A），
# 纯期望代价规则会驳回过多。在 B05 验证批上实测：偏置 0 -> 决策增量 0.115，
# 偏置 0.5~1.0 -> 0.20~0.21，且是宽平台（不是尖峰）。取 0.5 保守一半。
ALLOW_BIAS = 0.5

CAT_COLS = [
    "cate_code", "cate_group", "shop_main_cate", "supplier_region",
    "fulfillment_mode", "supplier_layer", "shop_level",
    "score_band", "onsale_band", "follow_band",
]
FLAG_COLS = [
    "has_price_ref", "n_attr_rows", "n_attr_types", "is_complete",
    "is_old_shop", "is_fashion_shop", "is_quality_shop",
    "is_potential_shop", "is_mid_price_shop",
]


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def _hit_to_num(s):
    """'00-05%' -> 0.025；'无历史'/空 -> NaN。"""
    if pd.isna(s):
        return np.nan
    m = re.match(r"(\d+)-(\d+)%", str(s))
    return (int(m.group(1)) + int(m.group(2))) / 200.0 if m else np.nan


def build_frame(train, test, hist, trend):
    """把主表 + 店铺历史 + 类目趋势拼成一张带特征的表。严格截止。"""
    train = train.copy()
    train["_is_test"] = 0
    test = test.copy()
    test["_is_test"] = 1
    df = pd.concat([train, test], ignore_index=True, sort=False)

    # listing_batch -> 序号（只用于和 hist/trend 的 batch 对齐，不当作"第几个月"特征）
    batches = sorted(set(df["listing_batch"].dropna().unique()) |
                     set(hist["batch"].dropna().unique()) |
                     set(trend["batch"].dropna().unique()))
    b2i = {b: i for i, b in enumerate(batches)}
    df["_bi"] = df["listing_batch"].map(b2i)

    # ---- 店铺历史：batch = 当前批次 的行 == "进入本批次之前" ----
    h = hist.copy()
    h["_bi"] = h["batch"].map(b2i)
    h["hit_num"] = h["hit_rate_band"].map(_hit_to_num)
    h_cur = h[["shop_id", "_bi", "cum_sku", "hit_num", "gmv_band"]]
    df = df.merge(h_cur, on=["shop_id", "_bi"], how="left")

    # 再往上一批（用于"这家店上一批又上了多少 SKU"的增量）
    h_prev = h[["shop_id", "_bi", "cum_sku"]].copy()
    h_prev["_bi"] = h_prev["_bi"] + 1          # 与商品的 _bi 对齐后 = 上一批次快照
    h_prev = h_prev.rename(columns={"cum_sku": "cum_sku_prev"})
    df = df.merge(h_prev, on=["shop_id", "_bi"], how="left")
    df["cum_sku_delta"] = df["cum_sku"] - df["cum_sku_prev"]

    # ---- 类目趋势：demand_index 用 batch = 当前批次（= 上一批结算后，已滞后）----
    t = trend.copy()
    t["_bi"] = t["batch"].map(b2i)
    t_cur = t[["cate_code", "_bi", "demand_index", "supply_count"]]
    df = df.merge(t_cur, on=["cate_code", "_bi"], how="left")

    t_prev = t[["cate_code", "_bi", "demand_index"]].copy()
    t_prev["_bi"] = t_prev["_bi"] + 1
    t_prev = t_prev.rename(columns={"demand_index": "demand_prev"})
    df = df.merge(t_prev, on=["cate_code", "_bi"], how="left")

    # ---- 同批次内可比化的供给/需求（绝对值不可比，必须做批次内相对化）----
    df["supply_log"] = np.log1p(df["supply_count"].clip(lower=0))
    df["demand_log"] = np.log1p(df["demand_index"].clip(lower=0))
    g = df.groupby("_bi")
    df["supply_log_rel"] = df["supply_log"] - g["supply_log"].transform("median")
    df["demand_log_rel"] = df["demand_log"] - g["demand_log"].transform("median")
    df["supply_rank"] = df.groupby("_bi")["supply_count"].rank(pct=True)
    df["supply_demand"] = df["supply_log"] - df["demand_log"]
    df["demand_trend"] = df["demand_index"] - df["demand_prev"]
    # 同一叶子类目在本批次的样本占比（比例，跨批次可比）
    cnt = df.groupby(["cate_code", "_bi"])["item_id"].transform("size")
    df["cate_batch_share"] = cnt / g["item_id"].transform("size")
    return df


def make_matrix(df, fit_mask):
    """构造特征矩阵。类别列在整表上统一编码，保证训练/预测的编码一致。"""
    X = pd.DataFrame(index=df.index)
    for c in CAT_COLS:
        X[c] = df[c].astype("object").where(df[c].notna(), "__NA__").astype("category")
    X["price_log"] = np.log1p(pd.to_numeric(df["price"], errors="coerce").clip(lower=0))
    X["price_isnull"] = df["price"].isna().astype(int)
    for c in FLAG_COLS:
        X[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["cum_sku", "hit_num", "gmv_band", "cum_sku_prev", "cum_sku_delta",
              "demand_index", "supply_count", "supply_log", "demand_log",
              "supply_log_rel", "demand_log_rel", "supply_rank",
              "supply_demand", "demand_trend", "cate_batch_share"]:
        X[c] = pd.to_numeric(df[c], errors="coerce")
    return X


def add_text_features(df, X, train_mask):
    """attr_vals -> TF-IDF -> (OOF 逻辑回归打分, SVD 稠密向量)。"""
    train_mask = pd.Series(np.asarray(train_mask).astype(bool), index=X.index)
    txt = df["attr_vals"].map(lambda s: "" if pd.isna(s) else str(s).replace("；", " ").strip())
    vec = TfidfVectorizer(token_pattern=r"[^\s]+", min_df=3, max_features=8000,
                          sublinear_tf=True, ngram_range=(1, 1))
    A = vec.fit_transform(txt)

    # 文本单独训一个 "是不是 S/A" 的模型：训练行用 OOF 分（防泄漏），预测行用全量拟合
    y_sa = df.loc[train_mask, "tier"].isin(["S", "A"]).astype(int).to_numpy()
    Atrain = A[train_mask.to_numpy()]
    oof = np.full(len(df), np.nan)
    idx = np.where(train_mask.to_numpy())[0]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr_i, va_i in skf.split(Atrain, y_sa):
        m = LogisticRegression(max_iter=2000, C=1.0, solver="liblinear")
        m.fit(Atrain[tr_i], y_sa[tr_i])
        oof[idx[va_i]] = m.predict_proba(Atrain[va_i])[:, 1]
    full = LogisticRegression(max_iter=2000, C=1.0, solver="liblinear")
    full.fit(Atrain, y_sa)
    oof[idx] = oof[idx]                     # 训练行保持 OOF
    test_idx = np.where(~train_mask.to_numpy())[0]
    oof[test_idx] = full.predict_proba(A[test_idx])[:, 1]

    X["txt_sa"] = oof
    svd = TruncatedSVD(n_components=24, random_state=SEED)
    S = svd.fit_transform(A)
    for i in range(S.shape[1]):
        X[f"svd{i}"] = S[:, i]
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--rounds", type=int, default=300, help="LightGBM 轮数（开发用，正式提交用默认值）")
    ap.add_argument("--no-text", action="store_true", help="关闭 attr_vals 文本特征（消融用）")
    a = ap.parse_args()

    d = a.data_dir
    train = read_csv(os.path.join(d, "train.csv"))
    test = read_csv(os.path.join(d, "test.csv"))
    hist = read_csv(os.path.join(d, "shop_hist_monthly.csv"))
    trend = read_csv(os.path.join(d, "category_trend.csv"))

    # 若数据目录带 cost_matrix.csv，以它为准（题包规定不可修改，仅读取）
    cm_path = os.path.join(d, "cost_matrix.csv")
    if os.path.exists(cm_path):
        try:
            cm = read_csv(cm_path)
            for _, r in cm.iterrows():
                t, dec, c = str(r["true_tier"]).strip(), str(r["decision"]).strip().lower(), float(r["cost"])
                if t in TIER2I:
                    j = TIER2I[t]
                    if dec in ("allow", "放行", "1"):
                        COST_ALLOW[j] = c
                    elif dec in ("reject", "驳回", "0"):
                        COST_REJECT[j] = c
        except Exception:
            pass  # 保持默认值

    # 由代价表推出"放行优于驳回"的判定向量：p·(驳回代价 - 放行代价) > 0 => 放行
    stat_w = COST_REJECT - COST_ALLOW
    df = build_frame(train, test, hist, trend)
    train_mask = df["_is_test"] == 0
    X = make_matrix(df, train_mask)
    if not a.no_text:
        X = add_text_features(df, X, train_mask)

    cat_cols = [c for c in CAT_COLS if c in X.columns]
    X_train = X[train_mask]
    X_test = X[~train_mask]
    y = df.loc[train_mask, "tier"].map(TIER2I).to_numpy()

    # 固定轮数（不用验证集做早停），保证任何输入下都能跑完且确定性
    params = dict(
        objective="multiclass", num_class=5, learning_rate=0.04,
        num_leaves=48, min_data_in_leaf=60, feature_fraction=0.75,
        bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0,
        seed=SEED, deterministic=True, force_row_wise=True,
        num_threads=1, verbose=-1,
    )
    n_rounds = a.rounds
    booster = lgb.train(params, lgb.Dataset(X_train, y, categorical_feature=cat_cols),
                        num_boost_round=n_rounds)

    proba = booster.predict(X_test)
    proba = np.clip(proba, 0.0, 1.0)
    proba = proba / np.maximum(proba.sum(axis=1, keepdims=True), 1e-12)

    score = (proba @ GAIN) / 15.0
    # 放行优于驳回的边际：由代价表推出的 stat_w（默认 = 12pS+8pA-3pC-4pD）
    stat = proba @ stat_w
    decision = np.where(stat >= -ALLOW_BIAS, "放行", "驳回")

    out = pd.DataFrame({
        "item_id": df.loc[~train_mask, "item_id"].to_numpy(),
        "score": np.clip(score, 0.0, 1.0),
        "decision": decision,
    })
    out["score"] = out["score"].map(lambda v: "%.6f" % v)
    out.to_csv(a.out, index=False, encoding="utf-8")
    print("已写入 %s（%d 行，放行 %d / 驳回 %d）"
          % (a.out, len(out), int((out.decision == "放行").sum()), int((out.decision == "驳回").sum())))


if __name__ == "__main__":
    main()
