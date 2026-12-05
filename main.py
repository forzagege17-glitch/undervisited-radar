#!/usr/bin/env python3
"""Undervisited Radar: rank eligible games by breakout probability.

Reads snapshot JSON files from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out. Pure standard library.

Model summary (fitted on the 12 public practice snapshots):
  * Robust per-game features from the 14 daily counts: winsorized
    log-linear growth slope (full window, recent 7 days, 3-day blocks),
    robust recent level, spike ratios, favorites share and session
    length (staying power), age/launch terms, and week-level platform
    drift (median slopes of established and eligible games).
  * A ridge regression predicts log(next-30-days visits); a logistic
    regression predicts breakout directly. Ranks are averaged
    (0.7 ridge / 0.3 logistic).
  * The snapshot's week kind (none / quiet / normal / viral) is read
    from platform drift; breakout probabilities are calibrated so
    their sum matches the kind's expected breakout count, and the
    number of picks maximizes the expected official score under a
    seeded Monte Carlo over the kind's breakout-count range.
    A none-kind week yields an empty list.
"""

import json
import math
import os
import random

# Fitted constants (ridge on log1p(next30), lambda=20; logistic on
# breakout; both on standardized features, trained on all 12 practice
# snapshots). Feature order is the order built in features() below.
MEAN = [8.0603, 4.6847, 0.010656, 0.010439, 0.015801, -0.00021696, 0.18938,
        1.1237, 0.92148, 0.052467, 2.5577, 3.5728, 0.14366, 0.12308, 3.3611,
        0.011235, 0.01393, 0.010759, 0.54776, 0.84029, 0.0075303, 0.11739,
        -0.075339, 0.028252, -0.00098991, 0.0037724, 5.2435, 0.86257,
        0.011336, 0.87228]
SD = [1.315, 1.5141, 0.09358, 0.11261, 0.080276, 0.065068, 0.096797,
      0.65023, 0.54893, 0.029847, 0.55738, 1.5817, 0.35074, 0.54054, 1.5443,
      0.088473, 0.074465, 0.062896, 0.36987, 2.0889, 0.021821, 0.32729,
      0.88438, 0.43897, 0.018455, 0.018643, 1.6778, 2.1424, 0.10492, 0.8127]
RIDGE_W = [0.22152, 0.2062, 0.0066926, -0.012897, 0.061465, -0.031947,
           -0.052264, -0.83352, -0.064712, 0.058295, 0.08211, -0.50107,
           0.26995, 0.093123, -0.17743, 0.026244, 0.17584, 0.53089,
           -0.1274, -0.20941, 0.00039632, 0.16599, 0.1882, 0.22146,
           0.13736, -0.046087, 0.98421, -0.18451, -0.027091, -0.054317]
RIDGE_YM = 8.00947
LOG_W = [0.18592, 0.30796, 0.10669, 0.013205, 0.1812, -0.13059, -0.2393,
         -0.32359, -0.16317, 0.16563, 0.13768, -0.069425, -0.038906,
         0.025299, -0.3022, 0.075884, 0.25713, 0.39363, 0.053216,
         0.013151, 0.051701, 0.096045, -0.052136, 0.090353, 0.25174,
         0.23382, 0.15763, 0.012572, -0.030158, 0.040799]
LOG_B0 = -4.19434

S_SCALE = 0.55          # lognormal scale for P(breakout) from ridge
ENS_W = 0.7             # rank weight of ridge vs logistic
LOG100K = math.log(100000.0)
RANK_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
RANK_CUM = [sum(RANK_W[:k]) for k in range(11)]
T_MID = {"none": 0.0, "quiet": 3.0, "normal": 6.0, "viral": 14.5}
T_RANGE = {"none": (0, 0), "quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}


def median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def daily_of(game):
    d = game.get("daily_visits") or []
    out = []
    for x in d:
        v = num(x, 0.0)
        out.append(v if v > 0 else 0.0)
    return out


def seg_of(game, d):
    age = int(num(game.get("days_since_release"), len(d) or 1))
    age = max(1, age)
    return (d[-age:] if age < 14 else d) or d or [0.0], age


def features(game, mes, mgs):
    d = daily_of(game)
    seg, age = seg_of(game, d)
    visits = num(game.get("visits"), 1e9)
    m = median(seg)
    cap = 3.0 * m + 15.0
    ys = [math.log1p(min(x, cap)) for x in seg]
    g = slope(ys)
    g7 = slope(ys[-7:])
    blocks = [sum(seg[i:i + 3]) / len(seg[i:i + 3]) for i in range(0, len(seg), 3)]
    gb = slope([math.log1p(b) for b in blocks]) / 3.0 if len(blocks) >= 2 else 0.0
    n = len(ys)
    if n >= 3:
        mx = (n - 1) / 2.0
        my = sum(ys) / n
        rsd = math.sqrt(sum((ys[i] - (my + g * (i - mx))) ** 2 for i in range(n)) / n)
    else:
        rsd = 0.3
    level = median(seg[-5:])
    level3 = median(seg[-3:])
    spike = max(seg) / (m + 1.0)
    spike_r = max(seg[-3:]) / (m + 1.0)
    favr = num(game.get("favorites")) / max(1.0, visits)
    sess = num(game.get("avg_session_min"), 10.0)
    stay = min(2.0, 0.5 * (favr / 0.07) + 0.5 * (sess / 15.0))
    need = (100000.0 - visits) / 30.0
    hist_w = min(age, 14) / 14.0
    young = 1.0 if age <= 5 else 0.0
    vel = (sum(d) / max(1, len(d))) / max(1.0, visits / max(age, 1))
    lmax = math.log1p(max(seg))
    g_post = slope(ys[1:]) if age <= 6 and len(ys) >= 3 else g
    return [
        math.log1p(visits), math.log1p(level), g, g7, gb, g7 - g, rsd,
        math.log1p(spike), math.log1p(spike_r), favr, math.log1p(sess),
        math.log(age), young, math.log((level3 + 1.0) / (m + 1.0)),
        math.log(max(need, 1.0) / (level + 1.0)), g * stay, gb * stay,
        g * hist_w, sum(d) / max(1.0, visits), young * math.log1p(level),
        young * favr, young * stay, math.log(max(vel, 0.01)),
        math.log(((d[-1] if d else 0.0) + 1.0) / (level3 + 1.0)),
        mes, mgs, lmax, young * lmax, g_post, stay * stay,
    ]


def week_feats(games):
    est_slopes = []
    elig_slopes = []
    for game in games:
        d = daily_of(game)
        if num(game.get("visits"), 1e9) >= 25000:
            if sum(d) > 200:
                est_slopes.append(slope([math.log1p(x) for x in d]))
        else:
            seg, _ = seg_of(game, d)
            if sum(seg) >= 100:
                m = median(seg)
                cap = 3.0 * m + 15.0
                elig_slopes.append(slope([math.log1p(min(x, cap)) for x in seg]))
    return median(est_slopes), median(elig_slopes)


def kind_weights(mes, mgs):
    def sig(x):
        return 1.0 / (1.0 + math.exp(-x))
    w_viral = sig((mgs - 0.020) / 0.004)
    w_none = sig((-0.016 - mes) / 0.003) * sig((-0.011 - mgs) / 0.003)
    w_normal = sig((mgs + 0.0015) / 0.003) * (1.0 - w_viral)
    w_quiet = max(0.0, 1.0 - w_viral - w_none - w_normal)
    tot = w_viral + w_none + w_normal + w_quiet
    return {"none": w_none / tot, "quiet": w_quiet / tot,
            "normal": w_normal / tot, "viral": w_viral / tot}


def calibrate(probs, target):
    if target <= 0:
        return [min(p, 0.02) for p in probs]
    logits = [math.log(p / (1.0 - p)) if 0.0 < p < 1.0 else None for p in probs]

    def total(shift):
        s = 0.0
        for p, lg in zip(probs, logits):
            s += 1.0 / (1.0 + math.exp(-(lg + shift))) if lg is not None else p
        return s

    lo, hi = -8.0, 8.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if total(mid) < target:
            lo = mid
        else:
            hi = mid
    shift = 0.5 * (lo + hi)
    return [1.0 / (1.0 + math.exp(-(lg + shift))) if lg is not None else p
            for p, lg in zip(probs, logits)]


def choose_k(probs, kw, sims=2000):
    rng = random.Random(20261206)
    top = probs[:10]
    max_k = len(top)
    kinds = list(kw.items())
    esum = [0.0] * 11
    for _ in range(sims):
        u = rng.random()
        acc = 0.0
        kind = "quiet"
        for name, wgt in kinds:
            acc += wgt
            if u <= acc:
                kind = name
                break
        lo, hi = T_RANGE[kind]
        total_brk = rng.randint(lo, hi) if hi > lo else lo
        hits = [1 if rng.random() < p else 0 for p in top]
        total_brk = max(total_brk, sum(hits))
        if total_brk == 0:
            esum[0] += 1.0
            continue
        pref = [0.0] * (max_k + 1)
        run = 0.0
        for i in range(max_k):
            if hits[i]:
                run += RANK_W[i]
            pref[i + 1] = run
        cap_t = min(total_brk, 10)
        for k in range(1, max_k + 1):
            esum[k] += pref[k] / RANK_CUM[k if k >= cap_t else cap_t]
    return max(range(max_k + 1), key=lambda k: esum[k])


def solve(data):
    games = data.get("games") or []
    mes, mgs = week_feats(games)
    kw = kind_weights(mes, mgs)
    items = []
    for game in games:
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        visits = num(game.get("visits"), 1e9)
        if visits >= 25000:
            continue
        x = features(game, mes, mgs)
        z = [(x[j] - MEAN[j]) / SD[j] for j in range(len(x))]
        yhat = RIDGE_YM + sum(RIDGE_W[j] * z[j] for j in range(len(z)))
        endhat = visits + math.expm1(yhat)
        p_ridge = 1.0 / (1.0 + math.exp(
            -(math.log(max(endhat, 1.0)) - LOG100K) / S_SCALE))
        s_log = LOG_B0 + sum(LOG_W[j] * z[j] for j in range(len(z)))
        p_log = 1.0 / (1.0 + math.exp(-s_log))
        items.append([p_ridge, p_log, gid])
    if not items:
        return []

    def ranks(key):
        order = sorted(range(len(items)), key=lambda i: (-items[i][key], items[i][2]))
        rk = [0] * len(items)
        for pos, i in enumerate(order):
            rk[i] = pos
        return rk

    r_ridge = ranks(0)
    r_log = ranks(1)
    for i, it in enumerate(items):
        it.append(ENS_W * r_ridge[i] + (1.0 - ENS_W) * r_log[i])
    items.sort(key=lambda t: (t[3], t[2]))
    probs = [it[0] for it in items]
    t_prior = sum(kw[k] * T_MID[k] for k in kw)
    probs = calibrate(probs, t_prior)
    if kw["none"] > 0.6 and probs[0] < 0.8:
        return []
    k = choose_k(probs, kw)
    return [it[2] for it in items[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        ranked = []
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as fh:
                data = json.load(fh)
            ranked = solve(data)
        except Exception:
            ranked = []
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
