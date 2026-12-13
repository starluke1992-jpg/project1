"""层次风险平价（HRP）+ 随机矩阵（RMT）去噪，以及按目标波动率放大的"满负荷权重"。

作者没有公开具体算法，这里实现三种候选分配方法，用作者披露的权重数字来判断哪种最接近：
  hrp       López de Prado（2016）原版：单链接聚类得到准对角顺序，按顺序对半二分，按逆方差组合方差分配。
            低波动资产（如 10 年国债）会拿到极大的名义权重。
  herc      按聚类树的实际分叉二分，每次分叉让两边风险相等（Raffinot 2018 的层次等风险思路）。
  class_rp  按大类等风险：大类内按波动率倒数，大类之间按各自组合波动率的倒数。
RMT 去噪（Marchenko–Pastur）：相关矩阵里落在随机噪声上界以内的特征值换成它们的平均值。只用 numpy。
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def corr_from_cov(cov: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(cov))
    return cov / np.outer(d, d)


def denoise_corr(corr: np.ndarray, n_obs: int) -> np.ndarray:
    """Marchenko–Pastur 去噪：特征值 ≤ (1 + √(N/T))² 的部分视为噪声，换成平均值（保持迹不变）。"""
    n = corr.shape[0]
    if n < 3 or n_obs <= n:
        return corr
    vals, vecs = np.linalg.eigh(corr)
    lam_plus = (1 + np.sqrt(n / n_obs)) ** 2
    noise = vals <= lam_plus
    if noise.sum() >= 2 and noise.sum() < n:
        vals = vals.copy()
        vals[noise] = vals[noise].mean()
    c = vecs @ np.diag(np.clip(vals, 1e-10, None)) @ vecs.T
    d = np.sqrt(np.diag(c))
    c = c / np.outer(d, d)
    np.fill_diagonal(c, 1.0)
    return c


def denoise_cov(cov: np.ndarray, n_obs: int) -> np.ndarray:
    d = np.sqrt(np.diag(cov))
    return denoise_corr(corr_from_cov(cov), n_obs) * np.outer(d, d)


def linkage_tree(corr: np.ndarray):
    """单链接聚类树：叶子是资产序号，内部节点是 (左子树, 右子树)。距离 = √(0.5 (1 − ρ))。"""
    n = corr.shape[0]
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0.0, None))
    clusters = {i: ([i], i) for i in range(n)}          # 键 -> (成员, 子树)
    while len(clusters) > 1:
        keys = list(clusters)
        best, pair = np.inf, None
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                d = dist[np.ix_(clusters[a][0], clusters[b][0])].min()
                if d < best - 1e-15:
                    best, pair = d, (a, b)
        a, b = pair
        (ma, ta), (mb, tb) = clusters[a], clusters.pop(b)
        clusters[a] = (ma + mb, (ta, tb))
    return next(iter(clusters.values()))[1]


def _leaves(tree) -> list:
    return [tree] if isinstance(tree, (int, np.integer)) else _leaves(tree[0]) + _leaves(tree[1])


def linkage_order(corr: np.ndarray) -> list:
    """单链接聚类的叶子顺序（准对角化）。"""
    return _leaves(linkage_tree(corr))


def _cluster_var(cov: np.ndarray, idx: list) -> float:
    sub = cov[np.ix_(idx, idx)]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def hrp_weights(cov: np.ndarray, corr: np.ndarray = None) -> np.ndarray:
    """返回和为 1 的正权重。"""
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)
    order = linkage_order(corr_from_cov(cov) if corr is None else corr)
    w = np.ones(n)
    stack = [order]
    while stack:
        c = stack.pop()
        if len(c) < 2:
            continue
        h = len(c) // 2
        left, right = c[:h], c[h:]
        v1, v2 = _cluster_var(cov, left), _cluster_var(cov, right)
        alpha = 1 - v1 / (v1 + v2)
        w[left] *= alpha
        w[right] *= 1 - alpha
        stack += [left, right]
    return w / w.sum()


def _sub_vol(cov: np.ndarray, idx: list, w: np.ndarray) -> float:
    return float(np.sqrt(w @ cov[np.ix_(idx, idx)] @ w))


def herc_weights(cov: np.ndarray, corr: np.ndarray = None) -> np.ndarray:
    """按聚类树分叉，自下而上：每个分叉处两边按各自子组合波动率的倒数分配（两边风险相等）。"""
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)
    tree = linkage_tree(corr_from_cov(cov) if corr is None else corr)

    def solve(node):
        if isinstance(node, (int, np.integer)):
            return [int(node)], np.ones(1)
        (il, wl), (ir, wr) = solve(node[0]), solve(node[1])
        vl, vr = _sub_vol(cov, il, wl), _sub_vol(cov, ir, wr)
        a = (1 / vl) / (1 / vl + 1 / vr)
        return il + ir, np.concatenate([wl * a, wr * (1 - a)])

    idx, w = solve(tree)
    out = np.zeros(n)
    out[idx] = w
    return out / out.sum()


def class_rp_weights(cov: np.ndarray, groups: list) -> np.ndarray:
    """大类等风险：大类内按波动率倒数，大类之间按大类组合波动率的倒数。groups：每个资产的大类。"""
    groups = np.asarray(groups)
    vol = np.sqrt(np.diag(cov))
    out = np.zeros(len(groups))
    inv_class = {}
    for g in dict.fromkeys(groups):
        idx = list(np.where(groups == g)[0])
        w = (1 / vol[idx]) / (1 / vol[idx]).sum()
        out[idx] = w
        inv_class[g] = 1 / _sub_vol(cov, idx, w)
    total = sum(inv_class.values())
    for g, iv in inv_class.items():
        out[groups == g] *= iv / total
    return out / out.sum()


METHODS = ("hrp", "herc", "class_rp")


def allocate(cov: np.ndarray, method: str = "herc", groups: list = None) -> np.ndarray:
    if method == "hrp":
        return hrp_weights(cov)
    if method == "herc":
        return herc_weights(cov)
    if method == "class_rp":
        return class_rp_weights(cov, groups)
    raise ValueError(f"未知的分配方法：{method}")


def full_load_weights(hist: pd.DataFrame, target_vol: float = 0.10, max_gross: float = 4.0,
                      min_history: int = 130, denoise: bool = True, method: str = "herc",
                      classes: dict = None) -> tuple:
    """满负荷权重：分配方法给出的权重按目标波动率放大，名义杠杆不超过 max_gross。

    hist：最近一段日超额收益。返回 (权重 Series, 放大前的事前年化波动)。
    """
    counts = hist.notna().sum()
    assets = [a for a in hist.columns if counts[a] >= min_history]
    if not assets:
        return pd.Series(dtype=float), np.nan
    r = hist[assets]
    cov = r.cov().to_numpy() * TRADING_DAYS
    if not np.all(np.isfinite(cov)):
        cov = np.nan_to_num(cov)
    n_obs = int(r.notna().all(axis=1).sum())
    if denoise and len(assets) >= 3:
        cov = denoise_cov(cov, n_obs)
    groups = [(classes or {}).get(a, a) for a in assets]
    w = allocate(cov, method, groups)
    vol = float(np.sqrt(w @ cov @ w))
    scale = min(target_vol / vol if vol > 0 else np.inf, max_gross / w.sum())
    return pd.Series(w * scale, index=assets), vol
