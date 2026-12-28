"""Paper-trading alerts for BTC/USD on 3-minute candles. It CANNOT place orders."""
import csv, json, os, sys, time, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
import pandas as pd
import backtester as bt

TF = 3
LAGOS = timezone(timedelta(hours=1))


def get_json(url):
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.load(r)


def fetch(now, days=3):
    """1-minute Bitstamp prices; only finished minutes in which a trade happened."""
    end, rows = int(now), {}
    for _ in range(days * 1440 // 1000 + 1):
        q = urllib.parse.urlencode({"step": 60, "limit": 1000, "end": end})
        data = get_json(f"https://www.bitstamp.net/api/v2/ohlc/btcusd/?{q}")["data"]["ohlc"]
        if not data:
            break
        for x in data:
            rows[int(x["timestamp"])] = [float(x[k]) for k in ("open", "high", "low", "close", "volume")]
        end = min(rows) - 60
    d = pd.DataFrame.from_dict(rows, orient="index", columns=["open", "high", "low", "close", "volume"])
    d = d.sort_index().rename_axis("timestamp").reset_index()
    return d[(d.volume > 0) & (d.timestamp + 60 <= now)].reset_index(drop=True)


def clock(t):
    return datetime.fromtimestamp(t, LAGOS).strftime("%d %b %H:%M")


def events(m1):
    """Every entry and exit as (time, key, message, trade)."""
    out = []
    for t in bt.backtest(m1, TF, keep_open=True).to_dict("records"):
        out.append((t["entry_time"], f"in{t['entry_time']}",
                    f"PAPER {t['side']} entry, {clock(t['entry_time'])}\nPrice {t['entry']:,.0f}\n"
                    f"Stop {t['stop']:,.0f}\nTarget {t['target']:,.0f}", None))
        if t["result"] != "open":
            out.append((int(t["exit_time"]), f"out{t['entry_time']}",
                        f"PAPER exit, {clock(t['exit_time'])}\nPrice {t['exit']:,.0f} ({t['result']})\n"
                        f"Result after estimated costs: ${t['net']:.2f}", t))
    return sorted(out, key=lambda e: e[0])


def send(text):
    body = json.dumps({"content": text}).encode()
    req = urllib.request.Request(os.environ["DISCORD_WEBHOOK_URL"].strip(), body,
                                 {"Content-Type": "application/json", "User-Agent": "btc-alerts/1.0"})
    urllib.request.urlopen(req, timeout=20).read()


def record(t, path="trades.csv"):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["entry_time", "side", "entry", "stop", "target", "exit_time", "exit", "result", "net_usd"])
        w.writerow([clock(t["entry_time"]), t["side"], t["entry"], t["stop"], t["target"],
                    clock(t["exit_time"]), t["exit"], t["result"], round(t["net"], 2)])


def run(now_fn=time.time, sleep=time.sleep):
    today = datetime.fromtimestamp(now_fn(), timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    at = lambda h, m=0: (today + timedelta(hours=h, minutes=m)).timestamp()
    start, noon, hard_stop = at(7), at(11), at(11, 45)     # 08:00, 12:00, 12:45 in Lagos
    since = hard_stop - 86400                              # already reported before this
    sent, errors, still_open = set(), 0, False
    while now_fn() < start:
        sleep(min(60, start - now_fn()))
    send("Watching BTC/USD (paper only).")
    while True:
        try:
            m1 = fetch(now_fn())
            ev = events(m1)
            for when, key, text, trade in ev:
                if when > since and key not in sent:
                    send(text)
                    sent.add(key)
                    if trade:
                        record(trade)
            errors = 0
            still_open = sum(k.startswith("in") for _, k, _, _ in ev) > sum(k.startswith("out") for _, k, _, _ in ev)
            if now_fn() >= hard_stop or (now_fn() >= noon + 180 and not still_open):
                break
        except Exception as e:
            errors += 1
            print("error:", type(e).__name__)
            if errors == 5:
                send("Warning: I have failed 5 times in a row. Check the program.")
            if now_fn() >= hard_stop:
                break
        sleep(60 - now_fn() % 60 + 5)
    send("Finished for today." + (" A trade is still open; I will report it next run." if still_open else ""))


if __name__ == "__main__":
    if "test" in sys.argv:
        n = len(fetch(time.time()))
        send(f"Test OK. I received {n} minutes of prices.")
    else:
        run()
