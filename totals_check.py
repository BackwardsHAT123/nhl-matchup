"""Weekly check: do the simulator's game-total probabilities (Over 5.5 / 6.5) carry real signal?

Over/Under best bets are off on the dashboard (2026-11-29) because the totals did not beat a flat
"every game the same" guess. This keeps scoring them so they can come back if that changes.

Two sources, both pre-game only:
  * backtest: data/processed/sgp_validation_legs.csv.gz (run sgp_validate.py first), last full season + this season
  * live:     log/sgp/<date>.json p_over55 / p_over65 as logged before each game
Each is graded against the official total minus the shootout winner credit (OT goals count), the way
sgp_validate.py grades it. The flat baseline uses the *previous* season's over rate (out of sample).

Signal rule, per line: (1) the simulator beats the flat baseline on log loss by at least MARGIN in BOTH
the last full season and this season (this season needs MIN_CUR games), and (2) it ranks games better
than chance over both seasons pooled (AUC at least 2 standard errors above 0.5). Writes docs/data/totals_check.json; "signal"
is true when the rule passes. The weekly workflow opens a GitHub issue when it does.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import PROC
from seasons import CUR

ROOT = Path(__file__).parent
MIN_CUR = 300
MARGIN = 0.002      # log-loss gain that counts; smaller gains are within week-to-week noise
LINES = (5.5, 6.5)


def ll(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def auc(p, y):
    """P(an over game had a higher predicted chance than an under game); 0.5 = no ranking skill."""
    p, y = np.asarray(p, float), np.asarray(y, bool)
    pos, neg = p[y], p[~y]
    if not len(pos) or not len(neg):
        return None
    r = pd.Series(np.r_[pos, neg]).rank().values[:len(pos)]
    return float((r.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc_z(p, y):
    """Hanley-McNeil standard error -> z-score of AUC against 0.5."""
    a = auc(p, y)
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if a is None or min(n1, n0) < 30:
        return a, None
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    se = np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))
    return a, float((a - 0.5) / se)


def results():
    r = pd.read_csv(PROC / "nhl_schedule_results.csv")
    r = r[r.state.isin(["OFF", "FINAL"])].copy()
    r["tot"] = r.home_score + r.away_score - (r.last_period == "SO").astype(int)
    return r[["gameId", "season", "tot"]]


def score(d, base_rate, line):
    y = (d.tot > line).values
    return dict(n=int(len(d)), pred=round(float(d.p.mean()), 4), actual=round(float(y.mean()), 4),
                ll_sim=round(ll(d.p, y), 4), ll_flat=round(ll(np.full(len(d), base_rate), y), 4),
                auc=None if (a := auc(d.p, y)) is None else round(a, 3))


def backtest_rows(res):
    f = PROC / "sgp_validation_legs.csv.gz"
    if not f.exists():
        return pd.DataFrame(columns=["gameId", "line", "p"])
    l = pd.read_csv(f)
    t = l[l.kind == "total"].copy()
    t = t[t.groupby(["gameId", "line"]).cumcount() == 0]     # make_legs adds Over before Under for each line
    return t[["gameId", "line", "p"]]


def live_rows():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "log" / "sgp" / "*.json"))):
        for g in json.load(open(f)).get("games", []):
            if g.get("backfill"):
                continue
            for line, k in ((5.5, "p_over55"), (6.5, "p_over65")):
                if g.get(k) is not None:
                    rows.append((g["gameId"], line, g[k]))
    return pd.DataFrame(rows, columns=["gameId", "line", "p"]).drop_duplicates(["gameId", "line"], keep="last")


def main():
    res = results()
    rate = {(s, line): float((res[res.season == s].tot > line).mean()) for s in res.season.unique() for line in LINES}
    out = dict(cur_season=int(CUR), min_cur_games=MIN_CUR, margin=MARGIN, backtest={}, live={}, pooled_auc={},
               signal=False, passing=[])
    for src, rows in (("backtest", backtest_rows(res)), ("live", live_rows())):
        d = rows.merge(res, on="gameId")
        if src == "backtest":
            for line in LINES:
                x = d[(d.line == line) & d.season.isin([CUR - 1, CUR])]
                a, z = auc_z(x.p, x.tot > line)
                out["pooled_auc"][str(line)] = dict(n=int(len(x)), auc=None if a is None else round(a, 3),
                                                    z=None if z is None else round(z, 2))
        for line in LINES:
            for s in (CUR - 1, CUR):
                x = d[(d.line == line) & (d.season == s)]
                if len(x) and (s - 1, line) in rate:
                    out[src][f"{s}_{line}"] = score(x, rate[(s - 1, line)], line)
    for line in LINES:
        a, b = out["backtest"].get(f"{CUR - 1}_{line}"), out["backtest"].get(f"{CUR}_{line}")
        z = out["pooled_auc"].get(str(line), {}).get("z")
        if (a and b and b["n"] >= MIN_CUR and z is not None and z >= 2
                and a["ll_sim"] <= a["ll_flat"] - MARGIN and b["ll_sim"] <= b["ll_flat"] - MARGIN):
            out["passing"].append(f"Over {line}")
    out["signal"] = bool(out["passing"])
    (ROOT / "docs" / "data" / "totals_check.json").write_text(json.dumps(out, indent=1))
    for src in ("backtest", "live"):
        for k, v in out[src].items():
            print(f"{src:8s} {k}: n={v['n']} pred {v['pred']:.3f} actual {v['actual']:.3f}  "
                  f"logloss sim {v['ll_sim']:.4f} vs flat {v['ll_flat']:.4f}  AUC {v['auc']}")
    print("pooled AUC:", out["pooled_auc"])
    print("SIGNAL:", out["signal"], out["passing"])


if __name__ == "__main__":
    main()
