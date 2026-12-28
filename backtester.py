"""BTC/USD backtester. Run:  python3 backtester.py  (needs data/btcusd_1min_all.csv.gz)"""
import numpy as np
import pandas as pd

COMMISSION = 0.001   # 0.10% of trade value, each side
SLIPPAGE = 0.0002    # 0.02% of price, each side, always against us
LOT = 0.01           # BTC, never changes
TIMEFRAMES = [5, 15, 30, 60]
MIN = 60


def load(path="data/btcusd_1min_all.csv.gz"):
    d = pd.read_csv(path, usecols=["timestamp", "open", "high", "low", "close", "volume"])
    # Zero-volume rows are filler: nobody traded, so they can't be used.
    return d[d.volume > 0].reset_index(drop=True)


def candles(m1, tf):
    g = m1.groupby(m1.timestamp // (tf * MIN) * (tf * MIN))
    c = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    return c   # index = candle OPEN time; usable only from index + tf minutes


def supertrend(c, period=12, mult=2.0):
    pc = c.close.shift()
    tr = pd.concat([c.high - c.low, (c.high - pc).abs(), (c.low - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().to_numpy()
    src, close = c.low.to_numpy(), c.close.to_numpy()   # source = low, as requested
    n = len(c)
    line, trend = np.full(n, np.nan), np.zeros(n, int)
    up = dn = np.nan
    t = 1
    for i in range(n):
        if np.isnan(atr[i]):
            continue
        nu, nd = src[i] - mult * atr[i], src[i] + mult * atr[i]
        pu, pd_ = (nu if np.isnan(up) else up), (nd if np.isnan(dn) else dn)
        up = max(nu, pu) if i and close[i - 1] > pu else nu
        dn = min(nd, pd_) if i and close[i - 1] < pd_ else nd
        if t == -1 and close[i] > pd_:
            t = 1
        elif t == 1 and close[i] < pu:
            t = -1
        trend[i], line[i] = t, up if t == 1 else dn
    return trend, line


def signals(c):
    ema = c.high.ewm(span=200, adjust=False, min_periods=200).mean()
    lo, hi = c.low.rolling(16).min(), c.high.rolling(16).max()
    k = (100 * (c.close - lo) / (hi - lo).replace(0, np.nan)).rolling(3).mean()
    trend, line = supertrend(c)
    prev = k.shift()
    cross_up = (prev < 30) & (k >= 30) & (prev.rolling(5).min() <= 20)
    cross_dn = (prev > 70) & (k <= 70) & (prev.rolling(5).max() >= 80)
    side = np.where((c.close > ema) & (trend == 1) & cross_up, 1,
                    np.where((c.close < ema) & (trend == -1) & cross_dn, -1, 0))
    return pd.DataFrame({"side": side, "stop": line, "ema": ema, "k": k}, index=c.index)


def exit_fill(side, stop, target, o, h, l):
    """Return (price, reason) if this minute closes the trade, else None.
    Stop is checked first: if both are touched in one minute we assume the loss."""
    if side == 1:
        if o <= stop: return o, "stop (gap)"
        if l <= stop: return stop, "stop"
        if l <= target < h: return target, "target"
    else:
        if o >= stop: return o, "stop (gap)"
        if h >= stop: return stop, "stop"
        if l < target <= h: return target, "target"
    return None


def backtest(m1, tf, sig=None, keep_open=False):
    if sig is None:
        sig = signals(candles(m1, tf))
    ts, o, h, l = (m1[x].to_numpy() for x in ("timestamp", "open", "high", "low"))
    s = sig[sig.side != 0]
    trades, last_day, free_at = [], None, 0
    for t0, side, stop in zip(s.index.to_numpy(), s.side.to_numpy(), s.stop.to_numpy()):
        ready = t0 + tf * MIN                       # candle has closed
        i = np.searchsorted(ts, ready)              # first traded minute after that
        if i >= len(ts) or ts[i] - ready >= tf * MIN:
            continue
        day, sec = divmod(int(ts[i]), 86400)
        if not 7 * 3600 <= sec < 11 * 3600:         # 08:00-12:00 Nigeria = 07:00-11:00 UTC
            continue
        if day == last_day or ts[i] < free_at:      # one a day, one at a time
            continue
        raw = o[i]
        if (raw - stop) * side <= 0:                # already past the stop: no trade
            continue
        # Fill at a traded price (inside the minute's range); charge the rest of slippage as cost.
        entry = min(raw * (1 + SLIPPAGE), h[i]) if side == 1 else max(raw * (1 - SLIPPAGE), l[i])
        risk = abs(entry - stop)
        target = entry + side * risk
        for j in range(i, len(ts)):
            hit = exit_fill(side, stop, target, o[j], h[j], l[j])
            if hit:
                break
        else:
            if keep_open:                           # used by the live alert program
                trades.append(dict(entry_time=int(ts[i]), side="BUY" if side == 1 else "SELL",
                                   entry=entry, stop=stop, target=target, result="open"))
                break
            continue                                # still open at end of data: not counted
        level, why = hit
        ex = max(level * (1 - SLIPPAGE), l[j]) if side == 1 else min(level * (1 + SLIPPAGE), h[j])
        extra_slip = (raw * SLIPPAGE - abs(entry - raw)) + (level * SLIPPAGE - abs(ex - level))
        gross = side * (level - raw) * LOT          # before any cost
        fill_pnl = side * (ex - entry) * LOT
        costs = gross - fill_pnl + extra_slip * LOT + COMMISSION * (entry + ex) * LOT
        net = gross - costs
        trades.append(dict(signal_candle=t0, entry_time=int(ts[i]), exit_time=int(ts[j]),
                           side="BUY" if side == 1 else "SELL", entry=entry, stop=stop, target=target,
                           exit=ex, result=why, gross=gross, costs=costs, net=net,
                           gross_R=gross / (risk * LOT), net_R=net / (risk * LOT)))
        last_day, free_at = day, ts[j] + MIN
    return pd.DataFrame(trades)


def stats(t):
    if len(t) == 0:
        return {"Trades": 0}
    eq = t.net.cumsum()
    loss = -t.net[t.net < 0].sum()
    return {"Trades": len(t),
            "Win rate before costs %": round(100 * (t.gross > 0).mean(), 1),
            "Win rate after costs %": round(100 * (t.net > 0).mean(), 1),
            "Profit before costs $": round(t.gross.sum(), 2),
            "Costs paid $": round(t.costs.sum(), 2),
            "Profit after costs $": round(t.net.sum(), 2),
            "Average per trade, before costs (R)": round(t.gross_R.mean(), 3),
            "Average per trade, after costs (R)": round(t.net_R.mean(), 3),
            "Profit factor": round(t.net[t.net > 0].sum() / loss, 2) if loss else None,
            "Worst drop $": round((eq - eq.cummax().clip(lower=0)).min(), 2)}


def year_ts(y):
    return int(pd.Timestamp(f"{y}-01-01", tz="UTC").timestamp())


def main():
    m1 = load()
    train = m1[m1.timestamp < year_ts(2017)].reset_index(drop=True)
    # Choose the candle size with 2012-2016 ONLY.
    choice = {}
    for tf in TIMEFRAMES:
        t = backtest(train, tf)
        choice[tf] = stats(t)
        print(tf, "min (2012-2016):", choice[tf])
    ok = [tf for tf in TIMEFRAMES if choice[tf]["Trades"] >= 100]
    best = max(ok, key=lambda x: choice[x]["Average per trade, after costs (R)"])
    print("LOCKED candle size:", best)

    # Indicators may warm up on earlier candles; trades only count from 2017.
    full = backtest(m1, best)
    a = backtest(train, best)
    b = full[full.entry_time >= year_ts(2017)].reset_index(drop=True)
    table = pd.DataFrame({"2012-2016 (build)": stats(a), "2017-2026 (test)": stats(b)})
    print(table.to_string())

    j = pd.concat([a.assign(period="build"), b.assign(period="test")], ignore_index=True)
    for col in ("signal_candle", "entry_time", "exit_time"):
        j[col] = pd.to_datetime(j[col], unit="s") + pd.Timedelta(hours=1)   # Nigeria time
    j["reason"] = np.where(j.side == "BUY",
                           "Above EMA, Supertrend buy, Stochastic rose 20 to 30",
                           "Below EMA, Supertrend sell, Stochastic fell 80 to 70")
    j.to_csv("trading_journal.csv", index=False)

    print("\nBy year (test):")
    y = pd.to_datetime(b.entry_time, unit="s").dt.year
    print(b.groupby(y).agg(trades=("net", "size"), gross=("gross", "sum"), net=("net", "sum")).round(2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(6, 7))
    for axis, (name, t) in zip(ax, (("2012-2016 (build)", a), ("2017-2026 (test)", b))):
        x = pd.to_datetime(t.exit_time, unit="s")
        axis.plot(x, t.gross.cumsum(), label="before costs")
        axis.plot(x, t.net.cumsum(), label="after costs")
        axis.axhline(0, color="gray", lw=0.8)
        axis.set_title(name); axis.set_ylabel("$ with 0.01 BTC"); axis.legend()
        axis.tick_params(axis="x", rotation=30)
    plt.tight_layout(); plt.savefig("results_chart.png", dpi=150)


if __name__ == "__main__":
    main()
