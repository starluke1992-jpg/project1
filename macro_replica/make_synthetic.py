"""生成一套合成数据，只用来检查代码能否跑通、看懂数据格式。
合成数据上的回测结果没有任何投资含义。

用法：python make_synthetic.py --out data_synthetic
      python make_synthetic.py --out data_async --async-frac 0.6 --crashes 4

--async-frac a：全球共同因子里有比例 a 的方差发生在亚洲（CN/JP）收盘之后，亚洲品种次日才反映。
               真实世界里中国、日本收盘比美国早十几个小时，日收益相关性会被低估，用来检验协方差估计。
--crashes k   ：插入 k 次股市急跌（约 10 个交易日、随后 30 日波动放大），用来检验尾部保护。
默认 0/0 时与原版输出完全一致。
"""
import argparse
import os

import numpy as np
import pandas as pd

# symbol, asset_class, region, sector, tag, 年化波动, 起始日期
UNIVERSE = [
    ("ES", "equity", "US", "", "", 0.17, None), ("NQ", "equity", "US", "", "", 0.22, None),
    ("FESX", "equity", "EU", "", "", 0.19, None), ("NKD", "equity", "JP", "", "", 0.20, None),
    ("Z", "equity", "UK", "", "", 0.15, None), ("IF", "equity", "CN", "", "", 0.22, None),
    ("IC", "equity", "CN", "", "", 0.27, "2015-04-16"), ("IM", "equity", "CN", "", "", 0.28, "2022-07-22"),
    ("TY", "bond", "US", "", "ust10y", 0.06, None), ("US", "bond", "US", "", "", 0.12, None),
    ("FGBL", "bond", "EU", "", "", 0.06, None), ("JGB", "bond", "JP", "", "", 0.03, None),
    ("G", "bond", "UK", "", "", 0.08, None), ("T", "bond", "CN", "", "", 0.04, "2015-03-20"),
    ("TF", "bond", "CN", "", "", 0.025, "2013-09-06"), ("TS", "bond", "CN", "", "", 0.012, "2018-08-17"),
    ("CL", "commodity", "US", "energy", "", 0.35, None), ("NG", "commodity", "US", "energy", "", 0.50, None),
    ("HG", "commodity", "US", "metal", "copper", 0.24, None), ("ZC", "commodity", "US", "agri", "", 0.25, None),
    ("ZS", "commodity", "US", "agri", "", 0.20, None), ("ZW", "commodity", "US", "agri", "", 0.28, None),
    ("RB", "commodity", "CN", "black", "", 0.24, None), ("I", "commodity", "CN", "black", "", 0.32, "2013-10-18"),
    ("CU", "commodity", "CN", "metal", "", 0.20, None), ("M", "commodity", "CN", "agri", "", 0.22, None),
    ("GC", "gold", "US", "", "gold", 0.15, None), ("AU", "gold", "CN", "", "", 0.14, None),
    ("6E", "fx", "US", "", "", 0.08, None), ("6J", "fx", "US", "", "", 0.10, None),
    ("6B", "fx", "US", "", "", 0.09, None), ("6A", "fx", "US", "", "", 0.11, None),
    ("DX", "fx", "US", "", "usd", 0.08, None),
]


def generate(out: str, seed: int = 7, trend: float = 0.3, async_frac: float = 0.0, crashes: int = 0,
             first: str = "2010-01-04", last: str = "2026-12-04"):
    """生成合成数据到 out 目录。参数含义见模块说明；默认值与命令行默认一致。"""
    a = argparse.Namespace(out=out, seed=seed, trend=trend, async_frac=async_frac, crashes=crashes)
    rng = np.random.default_rng(a.seed)
    dates = pd.bdate_range(first, last)
    T = len(dates)

    # 共同因子：全球股票、利率、商品、美元、中国
    F = rng.standard_normal((T, 5))
    # 异步收盘：全球因子 = 亚洲收盘前部分 E + 收盘后部分 L；亚洲品种当天只看到 E 和昨天的 L
    E, Lt = F[:, :4].copy(), np.zeros((T, 4))
    if a.async_frac > 0:
        Lt = np.random.default_rng(a.seed + 1000).standard_normal((T, 4))
    if a.crashes > 0:
        r3 = np.random.default_rng(a.seed + 2000)
        for t0 in r3.choice(np.arange(300, T - 60), size=a.crashes, replace=False):
            E[t0:t0 + 30] *= 1.8; Lt[t0:t0 + 30] *= 1.8          # 波动放大
            E[t0:t0 + 10, 0] -= 1.6; Lt[t0:t0 + 10, 0] -= 1.6    # 股票因子连续下跌
    af = a.async_frac
    F_west = F.copy(); F_asia = F.copy()
    F_west[:, :4] = np.sqrt(1 - af) * E + np.sqrt(af) * Lt
    F_asia[:, :4] = np.sqrt(1 - af) * E + np.sqrt(af) * np.vstack([np.zeros((1, 4)), Lt[:-1]])
    load = {"equity": [0.7, -0.2, 0.2, -0.1, 0.0], "bond": [-0.2, 0.8, 0.0, 0.0, 0.0],
            "commodity": [0.3, 0.0, 0.6, -0.2, 0.0], "gold": [0.0, 0.3, 0.2, -0.5, 0.0],
            "fx": [0.1, 0.0, 0.1, -0.8, 0.0]}

    os.makedirs(os.path.join(a.out, "prices"), exist_ok=True)
    rows = []
    for sym, ac, reg, sec, tag, vol, start in UNIVERSE:
        b = np.array(load[ac], dtype=float)
        if reg == "CN":
            b = b * 0.4; b[4] = 0.7 if ac != "bond" else -0.5
        if tag == "usd":
            b = -b
        idio = np.sqrt(max(1 - (b ** 2).sum(), 0.15))
        Fx = F_asia if reg in ("CN", "JP") else F_west
        z = Fx @ b + idio * rng.standard_normal(T)
        z /= z.std()
        # 缓慢变化的漂移项（让趋势跟踪有一点点优势）
        mu = np.zeros(T)
        for t in range(1, T):
            mu[t] = 0.996 * mu[t - 1] + a.trend * vol / 252 * 0.0894 * rng.standard_normal()  # 平稳时年化漂移标准差≈trend×波动
        r = mu + z * vol / np.sqrt(252)
        close = 100 * np.exp(np.cumsum(r - 0.5 * (vol ** 2) / 252))
        # 期限结构：慢变 carry（年化）
        carry = np.zeros(T)
        for t in range(1, T):
            carry[t] = 0.995 * carry[t - 1] + 0.1 * vol * 0.1 * rng.standard_normal()
        near_exp = dates + pd.offsets.MonthEnd(1) + pd.Timedelta(days=15)
        far_exp = near_exp + pd.DateOffset(months=3 if ac in ("equity", "bond", "fx") else 1)
        days = (far_exp - near_exp).days.values
        df = pd.DataFrame({"date": dates, "close": close, "near": close,
                           "far": close * np.exp(-carry * days / 365),
                           "near_expiry": near_exp.date, "far_expiry": far_exp.date})
        if start:
            df = df[df["date"] >= start]
        if df.empty:          # 上市日期晚于样本结束：不生成该品种
            continue
        df.to_csv(os.path.join(a.out, "prices", f"{sym}.csv"), index=False, float_format="%.6f")
        rows.append({"symbol": sym, "asset_class": ac, "region": reg, "sector": sec, "tag": tag})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "universe.csv"), index=False)

    months = pd.date_range(pd.Timestamp(first) - pd.offsets.MonthEnd(12), last, freq="ME")
    pmi = 50 + np.cumsum(rng.standard_normal(len(months)) * 0.6) * 0.3
    ci = np.cumsum(rng.standard_normal(len(months)))
    pd.DataFrame({"date": months, "cn_pmi": pmi, "cn_credit_impulse": ci}) \
        .to_csv(os.path.join(a.out, "macro.csv"), index=False, float_format="%.3f")
    print(f"合成数据已写入 {a.out}/（{len(UNIVERSE)} 个品种）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synthetic")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--trend", type=float, default=0.3, help="漂移强度（平稳年化漂移/波动），越大趋势越明显")
    ap.add_argument("--async-frac", type=float, default=0.0,
                    help="全球因子中发生在亚洲收盘后的方差比例（0=同步收盘）")
    ap.add_argument("--crashes", type=int, default=0, help="插入的股市急跌次数")
    a = ap.parse_args()
    generate(a.out, a.seed, a.trend, a.async_frac, a.crashes)


if __name__ == "__main__":
    main()
