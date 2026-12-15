"""下载真实行情，转换成回测框架的数据格式（data/universe.csv + data/prices/*.csv）。

用法：
    python tools/fetch_real_data.py --out data_real            # 首次约 15–25 分钟（新浪逐个合约下载），之后读缓存
    python run_backtest.py --data data_real --out output_real --benchmarks IF ES --start 2008-01-01

数据源（都是免费公开接口，质量不如万得/彭博/交易所数据，只适合研究）：
  - Yahoo Finance：海外 ETF 复权收盘价、13 周美国国债收益率（^IRX）、A 股 ETF 复权收盘价
  - 新浪财经期货：国内期货单个合约日线（上期所/大商所/中金所约 2018 年起，郑商所 2020-02 起）
    和主力连续（更早，未复权）

构建方法：
  1. 海外品种：ETF 总收益 − 美国短期国债收益 = "期货式"超额收益。ETF 持有的是现货或期货加现金，
     扣掉现金收益后与对应期货的收益基本一致（差在管理费，以及商品 ETF 的换月方式）。没有期限结构数据，
     海外品种只用趋势信号。
  2. 国内期货（有单个合约的时段）：按前一日持仓量选主力，只向更远月份换月，拼接比例复权连续价格；
     同时记录主力和次主力（更远月份中持仓最大者）的价格与到期日，用于计算期限结构 carry。
  3. 国内期货（更早的时段）：
       股指、国债：A 股 ETF 总收益 − 3% 年化资金成本（没有可靠的历史 Shibor 来源，用常数近似）
       商品、黄金：新浪主力连续（未复权），持仓量跳变的换月日收益置 0，去掉换月跳空
     拼接点之后完全使用合约数据。各品种的数据来源和拼接日期写在 <out>/DATA_NOTES.md。
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (research backtest)"}
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
SINA = "https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_x=/{svc}"
SINA_INNER = "InnerFuturesNewService.getDailyKLine"
SINA_CFFEX = "CffexFuturesService.getCffexFuturesDailyKLine"
CN_RF = 0.03          # 拼接前 A 股 ETF 代理用的人民币资金成本（年化，常数近似）

# ---------------- 品种清单 ----------------
# 海外：symbol -> (Yahoo 代码, asset_class, region, sector, tag, 说明)
GLOBAL = {
    "ES":   ("SPY",  "equity",    "US",   "",       "",       "标普500（SPY）"),
    "NQ":   ("QQQ",  "equity",    "US",   "",       "",       "纳斯达克100（QQQ）"),
    "FESX": ("FEZ",  "equity",    "EU",   "",       "",       "欧洲斯托克50（FEZ，美元计价）"),
    "NKD":  ("EWJ",  "equity",    "JP",   "",       "",       "日本股票（EWJ，美元计价）"),
    "Z":    ("EWU",  "equity",    "UK",   "",       "",       "英国股票（EWU，美元计价）"),
    "TY":   ("IEF",  "bond",      "US",   "",       "ust10y", "美国 7-10 年国债（IEF）"),
    "US":   ("TLT",  "bond",      "US",   "",       "",       "美国 20 年以上国债（TLT）"),
    "GBX":  ("BNDX", "bond",      "INTL", "",       "",       "美国以外全球债券，美元对冲（BNDX，2013 起）"),
    "CL":   ("USO",  "commodity", "US",   "energy", "",       "WTI 原油（USO）"),
    "NG":   ("UNG",  "commodity", "US",   "energy", "",       "天然气（UNG）"),
    "HG":   ("CPER", "commodity", "US",   "metal",  "copper", "铜（CPER；2011-12 前用基本金属 DBB 回填）"),
    "SI":   ("SLV",  "commodity", "US",   "metal",  "",       "白银（SLV）"),
    "ZC":   ("CORN", "commodity", "US",   "agri",   "",       "玉米（CORN）"),
    "ZS":   ("SOYB", "commodity", "US",   "agri",   "",       "大豆（SOYB）"),
    "ZW":   ("WEAT", "commodity", "US",   "agri",   "",       "小麦（WEAT）"),
    "GC":   ("GLD",  "gold",      "US",   "",       "gold",   "黄金（GLD）"),
    "6E":   ("FXE",  "fx",        "US",   "",       "",       "欧元（FXE）"),
    "6J":   ("FXY",  "fx",        "US",   "",       "",       "日元（FXY）"),
    "6B":   ("FXB",  "fx",        "US",   "",       "",       "英镑（FXB）"),
    "6A":   ("FXA",  "fx",        "US",   "",       "",       "澳元（FXA）"),
    "DX":   ("UUP",  "fx",        "US",   "",       "usd",    "美元指数（UUP）"),
}
GLOBAL_BACKFILL = {"HG": "DBB"}

# 国内期货：symbol -> (asset_class, sector, 拼接前代理, 主力合约最远到期天数, 说明)
#   代理："etf:<Yahoo 代码>" 或 "sina0"（新浪主力连续）或 ""（无）
CN = {
    "IF": ("equity", "", "etf:510300.SS", 70, "沪深300股指期货"),
    "IH": ("equity", "", "etf:510050.SS", 70, "上证50股指期货"),
    "IC": ("equity", "", "etf:510500.SS", 70, "中证500股指期货"),
    "IM": ("equity", "", "etf:512100.SS", 70, "中证1000股指期货"),
    "T":  ("bond", "", "etf:511260.SS", 120, "10年期国债期货"),
    "TF": ("bond", "", "etf:511010.SS", 120, "5年期国债期货"),
    "TS": ("bond", "", "", 120, "2年期国债期货"),
    "AU": ("gold", "", "sina0", 200, "沪金"),
    "RB": ("commodity", "black", "sina0", 200, "螺纹钢"),
    "HC": ("commodity", "black", "sina0", 200, "热卷"),
    "I":  ("commodity", "black", "sina0", 200, "铁矿石"),
    "J":  ("commodity", "black", "sina0", 200, "焦炭"),
    "JM": ("commodity", "black", "sina0", 200, "焦煤"),
    "CU": ("commodity", "metal", "sina0", 200, "沪铜"),
    "AL": ("commodity", "metal", "sina0", 200, "沪铝"),
    "ZN": ("commodity", "metal", "sina0", 200, "沪锌"),
    "NI": ("commodity", "metal", "sina0", 200, "沪镍"),
    "AG": ("commodity", "metal", "sina0", 200, "沪银"),
    "SC": ("commodity", "energy", "sina0", 200, "原油"),
    "TA": ("commodity", "energy", "sina0", 200, "PTA"),
    "MA": ("commodity", "energy", "sina0", 200, "甲醇"),
    "PP": ("commodity", "energy", "sina0", 200, "聚丙烯"),
    "L":  ("commodity", "energy", "sina0", 200, "塑料"),
    "RU": ("commodity", "energy", "sina0", 200, "橡胶"),
    "FG": ("commodity", "black", "sina0", 200, "玻璃"),
    "M":  ("commodity", "agri", "sina0", 200, "豆粕"),
    "Y":  ("commodity", "agri", "sina0", 200, "豆油"),
    "P":  ("commodity", "agri", "sina0", 200, "棕榈油"),
    "C":  ("commodity", "agri", "sina0", 200, "玉米"),
    "CF": ("commodity", "agri", "sina0", 200, "棉花"),
    "SR": ("commodity", "agri", "sina0", 200, "白糖"),
}
CFFEX = {"IF", "IH", "IC", "IM", "T", "TF", "TS"}
CONTRACT_YEARS = range(18, 28)


# ---------------- 下载（带缓存） ----------------
def _get(url, params=None, tries=5):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=30)
            if r.status_code == 200:
                return r.text
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last = str(e)
        time.sleep(1.5 * 2 ** i)
    raise RuntimeError(f"下载失败 {url} {params}: {last}")


def yahoo(sym, cache):
    f = os.path.join(cache, f"yahoo_{re.sub(r'[^A-Za-z0-9]', '_', sym)}.csv")
    if os.path.exists(f):
        return pd.read_csv(f, parse_dates=["date"], index_col="date")
    t = _get(YAHOO.format(sym=quote(sym)), dict(period1=0, period2=int(time.time()), interval="1d",
                                                  events="div,split", includeAdjustedClose="true"))
    r = json.loads(t)["chart"]["result"][0]
    tz = r["meta"]["exchangeTimezoneName"]
    idx = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    q = r["indicators"]["quote"][0]
    adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose") or q["close"]
    df = pd.DataFrame({"close": q["close"], "adjclose": adj}, index=pd.DatetimeIndex(idx, name="date"))
    df = df.dropna()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_csv(f)
    return df


def _parse_sina(text):
    m = re.search(r"\((\[.*\])\)", text, re.S)
    rows = json.loads(m.group(1)) if m else []
    if not rows:
        return pd.DataFrame(columns=["close", "oi", "volume"], index=pd.DatetimeIndex([], name="date"))
    if isinstance(rows[0], dict):
        df = pd.DataFrame(rows).rename(columns={"d": "date", "c": "close", "p": "oi", "v": "volume"})
    else:   # 中金所旧接口：[date, open, high, low, close, volume]
        df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"][:len(rows[0])])
        df["oi"] = np.nan
    df["date"] = pd.to_datetime(df["date"])
    for c in ("close", "oi", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.set_index("date")[["close", "oi", "volume"]].sort_index()


def sina(sym, cache, svc=SINA_INNER):
    f = os.path.join(cache, f"sina_{sym}.csv")
    if os.path.exists(f):
        return pd.read_csv(f, parse_dates=["date"], index_col="date")
    df = _parse_sina(_get(SINA.format(svc=svc), {"symbol": sym}))
    df = df[~df.index.duplicated(keep="last")]
    df.to_csv(f)
    return df


def contract_codes(prod):
    return [f"{prod}{y:02d}{m:02d}" for y in CONTRACT_YEARS for m in range(1, 13)]


def download_all(cache, workers=6):
    os.makedirs(cache, exist_ok=True)
    ysyms = ["^IRX"] + [v[0] for v in GLOBAL.values()] + list(GLOBAL_BACKFILL.values())
    ysyms += [CN[s][2][4:] for s in CN if CN[s][2].startswith("etf:")]
    for s in ysyms:
        yahoo(s, cache)
    jobs = [(s + "0", SINA_INNER) for s in CN if CN[s][2] == "sina0"]
    for prod in CN:
        jobs += [(c, SINA_INNER) for c in contract_codes(prod)]
    todo = [j for j in jobs if not os.path.exists(os.path.join(cache, f"sina_{j[0]}.csv"))]
    print(f"Yahoo {len(ysyms)} 个代码已就绪；新浪待下载 {len(todo)}/{len(jobs)} 个序列", flush=True)
    done = 0

    def one(job):
        time.sleep(0.15)
        return sina(job[0], cache, job[1])

    with ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(one, todo):
            done += 1
            if done % 200 == 0:
                print(f"  新浪 {done}/{len(todo)}", flush=True)



# ---------------- 清洗与构建 ----------------
def despike(px: pd.Series, thr=0.08):
    """去掉"一天暴涨暴跌、次日原样回来"的坏点（Yahoo 偶有此类错误），按对数价格插值。"""
    px = px[px > 0]
    r = px / px.shift(1) - 1
    nxt = r.shift(-1)
    bad = ((r.abs() > thr) & (nxt.abs() > thr) & (np.sign(r) != np.sign(nxt))
           & (((1 + r) * (1 + nxt) - 1).abs() < 0.3 * np.maximum(r.abs(), nxt.abs())))
    out = px.copy()
    out[bad] = np.nan
    return np.exp(np.log(out).interpolate(limit_area="inside")).dropna(), int(bad.sum())


def excess_returns(adj: pd.Series, rf_annual, basis: int):
    """总收益 − 资金成本（rf_annual 为年化小数的常数或序列，按前一交易日计息）。"""
    r = adj / adj.shift(1) - 1
    days = adj.index.to_series().diff().dt.days
    if isinstance(rf_annual, pd.Series):
        rf = rf_annual.reindex(rf_annual.index.union(adj.index)).ffill().reindex(adj.index).shift(1)
    else:
        rf = pd.Series(rf_annual, index=adj.index)
    return (r - rf * days / basis).iloc[1:]


def to_index(r: pd.Series, base=100.0):
    return base * (1 + r.fillna(0)).cumprod()


def load_contracts(prod, cache, asof):
    close, oi, expiry = {}, {}, {}
    for c in contract_codes(prod):
        f = os.path.join(cache, f"sina_{c}.csv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f, parse_dates=["date"], index_col="date")
        df = df[df["close"] > 0]
        if len(df) < 5:
            continue
        close[c], oi[c] = df["close"], df["oi"].fillna(0)
        last = df.index[-1]
        yy, mm = int(c[len(prod):len(prod) + 2]), int(c[-2:])
        # 已到期合约用最后交易日；未到期的用交割月 15 日近似
        expiry[c] = last if last < asof - pd.Timedelta(days=10) else pd.Timestamp(2000 + yy, mm, 15)
    if not close:
        return None
    C = pd.DataFrame(close).sort_index()
    O = pd.DataFrame(oi).reindex(C.index).fillna(0)
    return C, O, pd.Series(expiry)


def build_futures(prod, cache, asof, guard_days):
    """按前一日持仓量选主力（只向更远月份换月，临近到期强制换月），拼接比例复权收益，并给出 carry 所需的近/远月。"""
    got = load_contracts(prod, cache, asof)
    if got is None:
        return None
    C, O, E = got
    dates = C.index
    cols = list(C.columns)
    exp = E[cols].values
    Cv, Ov = C.values, O.values
    n = len(dates)
    held = [None] * n
    near = np.full(n, np.nan); far = np.full(n, np.nan)
    ne = [pd.NaT] * n; fe = [pd.NaT] * n
    ret = np.full(n, np.nan)
    cur = None

    def pick(i):
        """第 i 日收盘后可见信息下的主力和次主力（更远月份中持仓最大者）。"""
        d = dates[i]
        alive = (~np.isnan(Cv[i])) & (exp > d + pd.Timedelta(days=guard_days)) & (Ov[i] > 0)
        if not alive.any():
            return None, None
        o = np.where(alive, Ov[i], -1)
        b = int(np.argmax(o))
        later = alive & (exp > exp[b])
        f = int(np.argmax(np.where(later, Ov[i], -1))) if later.any() else None
        return b, f

    for i in range(n):
        b, f = pick(i)
        if b is not None:
            near[i], ne[i] = Cv[i, b], exp[b]
            if f is not None:
                far[i], fe[i] = Cv[i, f], exp[f]
        if i > 0 and cur is not None:
            p0, p1 = Cv[i - 1, cur], Cv[i, cur]
            if p0 > 0 and p1 > 0:
                ret[i] = p1 / p0 - 1
        held[i] = cur
        # 收盘后决定明天持有的合约
        if b is not None:
            if cur is None or exp[cur] <= dates[i] + pd.Timedelta(days=guard_days) or exp[b] > exp[cur]:
                cur = b
    held_name = [cols[h] if h is not None else None for h in held]
    out = pd.DataFrame({"ret": ret, "near": near, "far": far, "near_expiry": ne, "far_expiry": fe,
                        "held": held_name}, index=dates)
    out["held_dte"] = [(E[h] - d).days if h else np.nan for h, d in zip(held_name, dates)]
    out["held_oi"] = [O.at[d, h] if h else np.nan for h, d in zip(held_name, dates)]
    return out


def splice_date(fut: pd.DataFrame, max_dte: int, ref_oi: pd.Series = None, run=20):
    """合约数据"完整"的起点：持有合约离到期不超过 max_dte 天（说明真正的主力已在数据里），
    且（有参考时）其持仓不低于新浪主力连续持仓的一半，连续 run 个交易日成立。"""
    ok = (fut["held_dte"] <= max_dte) & fut["ret"].notna()
    if ref_oi is not None:
        ok &= (fut["held_oi"] / ref_oi.reindex(fut.index)).fillna(0) >= 0.5
    streak = ok.astype(int).groupby((~ok).cumsum()).cumsum()
    hit = np.nonzero(streak.values >= run)[0]
    return None if len(hit) == 0 else fut.index[hit[0] - run + 1]


def trim_listing_jump(px: pd.Series, thr=0.5):
    """ETF 上市初期偶有价格单位不一致（如单日 +170%），从最后一次 |收益|>thr 之后开始用。"""
    r = (px / px.shift(1) - 1).abs()
    big = r[r > thr]
    return px if big.empty else px.loc[big.index[-1]:]


def sina0_returns(s0: pd.DataFrame, roll_oi_jump: float):
    """新浪主力连续（未复权）的日收益；持仓量相对前一日跳变超过 roll_oi_jump（对数）的日子视为换月日，收益置 0。"""
    s0 = s0[s0["close"] > 0]
    r = s0["close"] / s0["close"].shift(1) - 1
    j = np.log(s0["oi"].where(s0["oi"] > 0)).diff().abs()
    roll = j > roll_oi_jump
    return r.where(~roll, 0.0).iloc[1:], roll


GUARD = {"IF": 2, "IH": 2, "IC": 2, "IM": 2, "T": 10, "TF": 10, "TS": 10}


def build(out, cache, roll_oi_jump=0.35):
    os.makedirs(os.path.join(out, "prices"), exist_ok=True)
    asof = yahoo("SPY", cache).index[-1]
    irx = yahoo("^IRX", cache)["close"].clip(lower=-0.1) / 100.0
    uni, notes, diag = [], [], []

    def write(sym, df):
        df.index.name = "date"
        df.to_csv(os.path.join(out, "prices", f"{sym}.csv"), float_format="%.6f", date_format="%Y-%m-%d")

    for sym, (tk, ac, reg, sec, tag, desc) in GLOBAL.items():
        adj, nb = despike(yahoo(tk, cache)["adjclose"])
        r = excess_returns(adj, irx, 360)
        src = f"Yahoo {tk} 总收益 − 3 个月美债"
        if sym in GLOBAL_BACKFILL:
            btk = GLOBAL_BACKFILL[sym]
            badj, nb2 = despike(yahoo(btk, cache)["adjclose"])
            rb = excess_returns(badj, irx, 360)
            rb = rb[rb.index < adj.index[0]]
            r = pd.concat([rb, r])
            nb += nb2
            src += f"；{adj.index[0].date()} 前用 {btk} 回填"
        write(sym, pd.DataFrame({"close": to_index(r)}))
        uni.append(dict(symbol=sym, asset_class=ac, region=reg, sector=sec, tag=tag))
        notes.append(dict(symbol=sym, name=desc, start=r.index[0].date(), splice="", source=src, bad_ticks=nb))

    for sym, (ac, sec, proxy, max_dte, desc) in CN.items():
        fut = build_futures(sym, cache, asof, GUARD.get(sym, 25))
        ref, s0 = None, None
        if proxy == "sina0":
            s0 = sina(sym + "0", cache)
            ref = s0["oi"]
        sd = splice_date(fut, max_dte, ref) if fut is not None else None
        empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], name="date"))
        fr = fut.loc[sd:, "ret"] if sd is not None else empty
        pr, nb, psrc = empty, 0, ""
        if proxy.startswith("etf:"):
            tk = proxy[4:]
            adj, nb = despike(trim_listing_jump(yahoo(tk, cache)["adjclose"]))
            pr = excess_returns(adj, CN_RF, 365)
            psrc = f"Yahoo {tk} 总收益 − {CN_RF:.0%}"
        elif proxy == "sina0":
            pr, roll = sina0_returns(s0, roll_oi_jump)
            psrc = f"新浪 {sym}0 主力连续（未复权，{int(roll.sum())} 个换月日收益置 0）"
        if sd is None and pr.empty:
            print(f"跳过 {sym}：没有数据")
            continue
        # 拼接前后的重叠段：比较代理与真实合约收益
        if sd is not None and not pr.empty:
            j = pd.concat([pr, fr], axis=1, keys=["proxy", "fut"], sort=True).dropna()
            j = j[j.index >= sd]
            if len(j) > 60:
                diag.append(dict(symbol=sym, proxy=psrc.split("（")[0], days=len(j),
                                 corr=j.corr().iloc[0, 1], vol_proxy=j["proxy"].std() * 252 ** 0.5,
                                 vol_fut=j["fut"].std() * 252 ** 0.5,
                                 mean_gap=(j["fut"].mean() - j["proxy"].mean()) * 252))
        r = pd.concat([pr[pr.index < sd] if sd is not None else pr, fr])
        df = pd.DataFrame({"close": to_index(r)})
        if sd is not None:
            nf = fut.loc[sd:, ["near", "far", "near_expiry", "far_expiry"]]
            df = df.join(nf)
            df["near_expiry"] = pd.to_datetime(df["near_expiry"]).dt.strftime("%Y-%m-%d")
            df["far_expiry"] = pd.to_datetime(df["far_expiry"]).dt.strftime("%Y-%m-%d")
        write(sym, df)
        uni.append(dict(symbol=sym, asset_class=ac, region="CN", sector=sec, tag=""))
        src = (psrc + ("；" if sd is not None else "") if psrc and (sd is None or (len(pr) and pr.index.min() < sd)) else "") + \
              (f"{sd.date()} 起新浪单合约拼接（按持仓选主力，比例复权，含近/远月 carry）" if sd is not None else "")
        notes.append(dict(symbol=sym, name=desc, start=r.index[0].date(), splice=sd.date() if sd is not None else "",
                          source=src, bad_ticks=nb))

    pd.DataFrame(uni).to_csv(os.path.join(out, "universe.csv"), index=False)
    write_notes(out, pd.DataFrame(notes), pd.DataFrame(diag), asof)
    print(f"完成：{len(uni)} 个品种 → {out}")


def write_notes(out, notes, diag, asof):
    L = ["# 真实数据说明", "",
         f"由 `tools/fetch_real_data.py` 生成，数据截至 {asof.date()}。来源是 Yahoo Finance 和新浪财经的免费接口，"
         "只适合研究；原始下载缓存在 `raw/`。", "",
         "## 各品种来源", "", "| 代码 | 名称 | 起始 | 合约数据起点 | 来源 | 清洗的坏点 |", "|---|---|---|---|---|---|"]
    for _, n in notes.iterrows():
        L.append(f"| {n.symbol} | {n['name']} | {n.start} | {n.splice} | {n.source} | {n.bad_ticks} |")
    if len(diag):
        L += ["", "## 拼接前代理的质量（在合约数据时段内比较代理与真实期货）", "",
              "年化收益差 = 期货 − 代理。股指的差主要是基差收敛（贴水）收益，商品的差主要是换月收益（展期收益）。"
              "代理时段缺少这部分收益，也没有 carry 信号。", "",
              "| 代码 | 代理 | 天数 | 相关 | 代理波动 | 期货波动 | 年化收益差 |", "|---|---|---|---|---|---|---|"]
        for _, d in diag.iterrows():
            L.append(f"| {d.symbol} | {d.proxy} | {d.days} | {d['corr']:.3f} | {d.vol_proxy:.1%} | "
                     f"{d.vol_fut:.1%} | {d.mean_gap:+.1%} |")
    L += ["", "## 与原文实盘口径的主要差异", "",
          "- 海外品种用 ETF 减现金收益近似期货：含管理费（约 0.1%–0.9%/年），商品 ETF 的换月方式与主力合约不同；没有海外期限结构 carry",
          "- 海外债券只有美国国债和美元对冲的全球债券（BNDX，2013 起），没有单独的德债、日债、英债",
          f"- 国内股指、国债在合约数据起点之前用 A 股 ETF 减 {CN_RF:.0%} 常数资金成本，不含股指期货贴水收益",
          "- 国内商品在合约数据起点之前用未复权主力连续，换月日用持仓量跳变识别，可能漏判或误判",
          "- 没有宏观数据（PMI、社融），引擎 B 只用量价信号",
          "- 收盘时间：海外 ETF 都按美东收盘，国内按北京时间收盘"]
    open(os.path.join(out, "DATA_NOTES.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_real")
    ap.add_argument("--cache", default=None, help="原始下载缓存目录，默认 <out>/raw")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-download", action="store_true", help="只用缓存，不联网")
    args = ap.parse_args()
    cache = args.cache or os.path.join(args.out, "raw")
    if not args.skip_download:
        download_all(cache, args.workers)
    build(args.out, cache)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--download-only":
        download_all(sys.argv[2])
    else:
        main()
