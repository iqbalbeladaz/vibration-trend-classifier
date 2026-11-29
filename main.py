#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun bounty).

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input) and writes
one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output), same stem.
Python 3.13 standard library only. Fully deterministic.

Method (from the kit rules):
  1. Split off low "floor" readings logged during inactive periods (Otsu split
     on log-values, only when the split is a wide gap with a much lower mean).
  2. Drop isolated sensor glitches (single readings far from both neighbours).
  3. Rules A/B: <15 active readings, or active span <14 days -> insufficient.
  4. Baseline = median of the first 10 days; departures are measured in log
     space against it, with a noise-adaptive threshold.
  5. Scan for the first sustained upward departure; classify its post-onset
     behaviour as step_stable / sustained_rise / spike_recovery.
  6. A clear upward departure only at the very end that cannot be confirmed
     (rule C) -> insufficient_data; otherwise no_change.
"""
import json
import math
import os
from statistics import median

MIN_SHIFT = 0.17   # log shift that counts as a real level change (~18%)
TRIG = 0.12        # log departure that triggers a candidate look
NOISE_MULT = 2.5


def _med(a):
    return median(a)


def _mad(a):
    if not a:
        return 0.0
    m = median(a)
    return 1.4826 * median([abs(x - m) for x in a])


# ---------------------------------------------------------------- floor split
def floor_split(vals):
    """Boolean mask: True = active (not a low floor reading).

    The split threshold is found on de-glitched values: a lone extreme
    glitch (30x high, 0.03x low) would otherwise hijack the Otsu split and
    make the whole baseline look like floor. Glitches are only excluded
    from the threshold search; the returned mask still covers them, so
    they count for rules A/B as the kit requires.
    """
    n = len(vals)
    if n < 4:
        return [True] * n
    g = glitch_mask(vals)
    core = [v for v, gg in zip(vals, g) if not gg]
    if len(core) < 4:
        core = list(vals)
    logs = sorted(math.log(v) for v in core)
    m = len(logs)
    ps = [0.0]
    for x in logs:
        ps.append(ps[-1] + x)
    total = ps[m]
    gap_min = math.log(1.0 / 0.7)      # adjacent-value ratio >= 1.43
    mean_gap_min = math.log(2.857)     # geometric-mean ratio >= 2.857
    best_var = -1.0
    best_k = -1
    for k in range(1, m - 2):
        if logs[k + 1] - logs[k] < gap_min:
            continue
        n0 = k + 1
        n1 = m - n0
        if n0 < 2 or n1 < 2:
            continue
        m0 = ps[n0] / n0
        m1 = (total - ps[n0]) / n1
        if m1 - m0 < mean_gap_min:
            continue
        var = (n0 * n1 / float(m * m)) * (m0 - m1) ** 2
        if var > best_var:
            best_var = var
            best_k = k
    if best_k < 0:
        return [True] * n
    # a split whose lower side is most of the series at a modest ratio is a
    # baseline regime (a step or a spike), not floor readings
    n0 = best_k + 1
    n1 = m - n0
    m0 = ps[n0] / n0
    m1 = (total - ps[n0]) / n1
    if n0 > 0.7 * m and m1 - m0 < math.log(4.0):
        return [True] * n
    thr = math.exp((logs[best_k] + logs[best_k + 1]) / 2.0)
    return [v > thr for v in vals]


def maybe_revert_floor(t, v, active):
    """Guard against splitting a genuine low baseline regime off as "floor".

    A split is reverted (everything treated as active) only when the lower
    cluster looks like a real baseline regime, not floor readings: it forms
    one contiguous initial block spanning >=14 days with >=15 readings, the
    active readings start late in the series, the level ratio is <10x, and
    the lower cluster's relative spread is no larger than the upper's.
    """
    n = len(v)
    idx_a = [i for i in range(n) if active[i]]
    idx_l = [i for i in range(n) if not active[i]]
    if not idx_a or len(idx_l) < 15:
        return active
    t0, t1 = t[0], t[-1]
    span = t1 - t0
    if span <= 0:
        return active
    if t[idx_a[0]] <= t0 + 0.25 * span:
        return active
    if t[idx_l[-1]] - t[idx_l[0]] < 14:
        return active
    la = [math.log(v[i]) for i in idx_a]
    ll = [math.log(v[i]) for i in idx_l]
    if max(la) - min(la) < 0:  # never
        return active
    ratio = math.exp(median(la) - median(ll))
    if ratio >= 10.0:
        return active
    # relative spread (coefficient of variation, linear space)
    def cv(xs):
        m = sum(xs) / len(xs)
        if m <= 0:
            return 9.9
        var = sum((x - m) ** 2 for x in xs) / len(xs)
        return math.sqrt(var) / m
    va = [v[i] for i in idx_a]
    vl = [v[i] for i in idx_l]
    if max(ll) - min(ll) > 0.7:
        return active
    if cv(vl) > 1.5 * max(cv(va), 0.05):
        return active
    return [True] * n


# ------------------------------------------------------------------- glitches
def glitch_mask(v):
    """True where a reading is an isolated glitch vs its active neighbours."""
    n = len(v)
    g = [False] * n
    for i in range(1, n - 1):
        lo = min(v[i - 1], v[i + 1])
        hi = max(v[i - 1], v[i + 1])
        if lo <= 0 or hi / lo >= 1.6:
            continue
        m = 0.5 * (v[i - 1] + v[i + 1])
        r = v[i] / m
        if r > 5.0 or r < 0.2:
            g[i] = True
    return g


def baseline_level(tc, yc):
    """Robust baseline: the densest cluster of the first-10-days log values.

    The median alone is pulled up by a restart transient or down by a few
    low readings; the densest +-0.12 log window tracks the level most early
    readings actually sit at. The window is extended (up to t0+14) only until
    it holds 8 readings.
    """
    t0 = tc[0]
    vals = [y for tt, y in zip(tc, yc) if tt < t0 + 10]
    if len(vals) < 8:
        extra = [y for tt, y in zip(tc, yc) if t0 + 10 <= tt < t0 + 14]
        vals = vals + extra[:max(0, 8 - len(vals))]
    if len(vals) < 3:
        vals = yc[:6]
    if len(vals) < 5:
        return median(vals)
    best = None  # (count, centre)
    for c in vals:
        cnt = sum(1 for x in vals if abs(x - c) <= 0.12)
        if best is None or cnt > best[0]:
            best = (cnt, c)
    cluster = [x for x in vals if abs(x - best[1]) <= 0.12]
    return median(cluster)


def smooth5(y):
    """5-point running median: suppresses single-reading noise while keeping
    a genuine multi-reading elevation. (A 3-point median proved too noisy:
    it lets baseline wander trigger false departures.)"""
    n = len(y)
    out = [0.0] * n
    for i in range(n):
        lo = i - 2
        if lo < 0:
            lo = 0
        hi = i + 3
        if hi > n:
            hi = n
        out[i] = median(y[lo:hi])
    return out


# -------------------------------------------------------------------- helpers
def refine_onset(tc, ys, i, lpost):
    """Onset = interpolated crossing of the midpoint level near index i."""
    n = len(tc)
    pre = ys[max(0, i - 10):i]
    lpre = median(pre) if pre else ys[0]
    mid = 0.5 * (lpre + lpost)
    # walk back from i for the last reading below mid (cap the walk)
    k = i - 1
    steps = 0
    while k >= 0 and ys[k] >= mid and steps < 10:
        k -= 1
        steps += 1
    if k < 0 or steps >= 10:
        if i > 0:
            return 0.5 * (tc[i - 1] + tc[i])
        return tc[i]
    y0, y1 = ys[k], ys[k + 1]
    t0, t1 = tc[k], tc[k + 1]
    if y1 == y0 or t1 == t0:
        return 0.5 * (t0 + t1)
    frac = (mid - y0) / (y1 - y0)
    if frac < 0.0:
        frac = 0.0
    elif frac > 1.0:
        frac = 1.0
    return t0 + frac * (t1 - t0)


def elevated_segment(tc, ys, base, i):
    """The elevated segment starting at/after i.

    First the raw run above base+TRIG, then tightened to the run above
    base + 40% of that run's peak: the recovery level after a spike often
    still sits a little above the baseline, and without the tightening the
    segment would leak into the recovery and look like a slow decay.
    Returns (start, end, peak_idx) inclusive, or None if too short."""
    n = len(tc)
    s = i
    while s < n and ys[s] - base <= TRIG:
        s += 1
    if s >= n:
        return None
    e = s
    while e + 1 < n and ys[e + 1] - base > TRIG:
        e += 1
    peak = max(ys[s:e + 1])
    thr2 = base + 0.4 * (peak - base)
    s2 = s
    while s2 <= e and ys[s2] <= thr2:
        s2 += 1
    if s2 > e:
        pk = s
        for k in range(s, e + 1):
            if ys[k] > ys[pk]:
                pk = k
        return (s, e, pk)
    e2 = s2
    while e2 + 1 < n and ys[e2 + 1] > thr2:
        e2 += 1
    pk = s2
    for k in range(s2, e2 + 1):
        if ys[k] > ys[pk]:
            pk = k
    return (s2, e2, pk)


def _lin_slope(x, y):
    n = len(x)
    if n < 2:
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    sxx = sum((xi - mx) ** 2 for xi in x)
    if sxx <= 0:
        return 0.0
    return sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / sxx


def refine_rise_onset(tc, ys, i):
    """Onset of a rise: the change point where a flat pre-phase gives way
    to a sustained climb.

    The baseline wanders, so the first time the level leaves its band can
    be days before the systematic climb starts; the slope break is where
    the climb actually begins. The search looks back before the first
    clear departure (a slow-starting rise leaves the band late) and picks
    the split with the steepest sustained climb after it, requiring the
    slope before it to be clearly smaller (a real break, not a baseline
    upswing, whose climb fades within days). Returns None when no clear
    break exists.
    """
    n = len(tc)
    lo = i
    while lo > 0 and tc[lo - 1] >= tc[i] - 15:
        lo -= 1
    hi = i
    while hi < n - 1 and tc[hi + 1] <= tc[i] + 30:
        hi += 1
    best = None
    for k in range(lo, hi + 1):
        xb = [tc[j] for j in range(max(0, k - 12), k) if tc[j] >= tc[k] - 10]
        yb = [ys[j] for j in range(max(0, k - 12), k) if tc[j] >= tc[k] - 10]
        xa = [tc[j] for j in range(k, min(n, k + 16)) if tc[j] <= tc[k] + 21]
        ya = [ys[j] for j in range(k, min(n, k + 16)) if tc[j] <= tc[k] + 21]
        if len(xb) < 3 or len(xa) < 3:
            continue
        sb = _lin_slope(xb, yb)
        sa = _lin_slope(xa, ya)
        if sa <= 0.012 or sb >= 0.5 * sa:
            continue
        if best is None or sa > best[0]:
            best = (sa, k)
    if best is None:
        return None
    k = best[1]
    return 0.5 * (tc[k - 1] + tc[k]) if k > 0 else tc[k]


def rise_onset(tc, ys, i, lpost):
    """Onset of a rise. When the level is already climbing right after the
    first departure, the rise starts there (midpoint crossing); when the
    departure is followed by a flat stretch, the climb starts later and the
    slope break locates it."""
    xa = [tc[j] for j in range(i, min(len(tc), i + 12)) if tc[j] <= tc[i] + 10]
    ya = [ys[j] for j in range(i, min(len(ys), i + 12)) if tc[j] <= tc[i] + 10]
    if len(xa) >= 3 and _lin_slope(xa, ya) > 0.02:
        return refine_onset(tc, ys, i, lpost)
    onset = refine_rise_onset(tc, ys, i)
    if onset is not None:
        return onset
    return refine_onset(tc, ys, i, lpost)


def is_transient(tc, ys, seg):
    """True when an elevated segment looks like a restart transient:
    brief, or decaying steadily from an early peak."""
    s, e, pk = seg
    dur = tc[e] - tc[s]
    cnt = e - s + 1
    if cnt <= 2 or dur < 1.0:
        return True
    m = cnt
    first = median(ys[s:s + max(1, m // 3)])
    last = median(ys[e - max(1, m // 3) + 1:e + 1])
    if first - last > 0.25:
        return True
    # peak in the first quarter and clear decay afterwards
    if pk <= s + max(1, m // 4) and first - last > 0.15 and dur < 4.0:
        return True
    return False


def count_episodes(ys, base, min_peak):
    """Number of distinct elevation episodes peaking above min_peak."""
    n = len(ys)
    count = 0
    k = 0
    while k < n:
        if ys[k] - base > TRIG:
            peak = ys[k]
            j = k
            while j + 1 < n and ys[j + 1] - base > TRIG:
                j += 1
                if ys[j] > peak:
                    peak = ys[j]
            if peak - base >= min_peak:
                count += 1
            k = j + 1
        else:
            k += 1
    return count


# ------------------------------------------------------------------ classify
def evaluate_candidate(tc, ys, base, i, thr, at):
    """Evaluate the departure starting at clean index i.

    All level checks are LOCAL to this departure: the level just after it,
    the level 1-3 weeks after it, and the peak of its own elevated segment.
    Nothing is taken from the far future, so a noise bump early in the
    series cannot inherit a real change that happens much later.

    Returns (label, onset), "transient", or None (not a confirmed change).
    """
    n = len(tc)
    post_n = n - i
    post_span = tc[-1] - tc[i]
    post_act = [a for a in at if a >= tc[i]]
    post_n_act = len(post_act)
    post_span_act = (post_act[-1] - post_act[0]) if post_n_act else 0.0
    confirmed = (post_n >= 7 and post_span >= 14) or \
        (post_n_act >= 7 and post_span_act >= 14)
    lpost5 = median(ys[i:i + 5])
    lpost3 = median(ys[i:i + 3])
    # level just after onset (first ten days): short enough that a later
    # change cannot leak into it, and the first readings must already be
    # elevated, so a noise bump days before a real change is not credited
    # with that change
    late = [ys[k] for k in range(i, n) if tc[k] <= tc[i] + 10]
    if len(late) < 3:
        late = ys[i:i + 10] or ys[i:]
    llate = median(late)
    # settled level: 1-3 weeks after onset (past any ramp / overshoot)
    settled = [ys[k] for k in range(i, n) if tc[i] + 7 <= tc[k] <= tc[i] + 21]
    if len(settled) < 3:
        settled = [ys[k] for k in range(i, n) if tc[i] + 3 <= tc[k] <= tc[i] + 14]
    if len(settled) < 3:
        # next readings after onset+7 (past any gap in the data)
        after = [ys[k] for k in range(i, n) if tc[k] > tc[i] + 7]
        settled = after[:5] or ys[i:]
    lsettled = median(settled)
    lend = median(ys[-5:])
    seg = elevated_segment(tc, ys, base, i)
    lpeak_seg = max(ys[seg[0]:seg[1] + 1]) if seg is not None else lpost5
    seg_level = median(ys[seg[0]:seg[1] + 1]) if seg is not None else lpost5

    if llate - base >= thr and lpost3 - base >= 0.08:
        # persistent change: step or rise
        if not confirmed:
            return None  # unconfirmed; the tail check decides
        if lend - lsettled >= MIN_SHIFT:
            return ("sustained_rise", rise_onset(tc, ys, i, lpost5))
        # a second upward departure later on = a two-stage rise
        # (only look past the settled window, so the candidate's own
        # elevation is never mistaken for a second stage)
        start2 = i + 1
        while start2 < n and tc[start2] <= tc[i] + 14:
            start2 += 1
        for j in range(start2, n):
            if ys[j] - lsettled >= 0.15:
                w = [ys[k] for k in range(j, n) if tc[k] <= tc[j] + 7]
                if len(w) >= 3 and median(w) - lsettled >= 0.15 \
                        and lend - lsettled >= 0.15:
                    return ("sustained_rise", rise_onset(tc, ys, i, lpost5))
        # spike whose late window happened to sit on elevated readings:
        # big decay from the peak to a lower final level
        if lpeak_seg - lend >= 0.25 and seg is not None:
            rec = (lpeak_seg - lend) / (lpeak_seg - base) \
                if lpeak_seg > base else 0.0
            if rec >= 0.5 and tc[seg[1]] - tc[seg[0]] >= 2.0 \
                    and not is_transient(tc, ys, seg):
                return ("spike_recovery", refine_onset(tc, ys, i, lpost5))
        return ("step_stable", refine_onset(tc, ys, i, lpost5))

    # A spike is a temporary elevation, so its own segment must be clearly
    # above baseline (a noise bump that merely returns to baseline is not
    # one); the bar is higher than for a persistent change.
    spike_thr = max(thr, 0.22)
    if lpeak_seg - base >= spike_thr and seg is not None \
            and (seg_level - base >= spike_thr or lpost5 - base >= spike_thr):
        if is_transient(tc, ys, seg):
            return "transient"
        dur = tc[seg[1]] - tc[seg[0]]
        cnt = seg[1] - seg[0] + 1
        if cnt < 2 or dur < 1.5:
            return "transient"
        # recurring pattern (cycles) rather than a one-off spike?
        if count_episodes(ys, base, 0.5 * (lpeak_seg - base)) >= 3:
            return None
        if not confirmed:
            return None
        if lend - base < 0.10:
            return ("spike_recovery", refine_onset(tc, ys, i, lpost5))
        if lend - base < MIN_SHIFT:
            rec = (lpeak_seg - lend) / (lpeak_seg - base) \
                if lpeak_seg > base else 0.0
            if rec >= 0.5:
                return ("spike_recovery", refine_onset(tc, ys, i, lpost5))
            return ("step_stable", refine_onset(tc, ys, i, lpost5))
        rec = (lpeak_seg - lend) / (lpeak_seg - base) \
            if lpeak_seg > base else 0.0
        if rec >= 0.5:
            return ("spike_recovery", refine_onset(tc, ys, i, lpost5))
        return ("step_stable", refine_onset(tc, ys, i, lpost5))
    return None


def short_spike_check(tc, yc, base, at):
    """A 2-3 reading spike is erased by the 5-point median smoother, so look
    for it on the raw clean values: a short run clearly above baseline that
    returns to baseline afterwards (and does not decay steadily like a
    restart transient)."""
    n = len(tc)
    k = 0
    while k < n:
        if yc[k] - base <= 0.30:
            k += 1
            continue
        j = k
        while j + 1 < n and yc[j + 1] - base > 0.30:
            j += 1
        cnt = j - k + 1
        dur = tc[j] - tc[k]
        if cnt >= 2 and dur >= 1.5 and median(yc[k:j + 1]) - base >= 0.38:
            pre = [a for a in at if a < tc[k]]
            post = [a for a in at if a >= tc[k]]
            if len(pre) >= 6 and (pre[-1] - pre[0]) >= 10 \
                    and len(post) >= 7 and (post[-1] - post[0]) >= 14:
                after = yc[j + 1:j + 6]
                if after and median(after) - base < 0.12:
                    first = median(yc[k:k + max(1, cnt // 2)])
                    last = median(yc[j - max(1, cnt // 2) + 1:j + 1])
                    if first - last <= 0.25:
                        onset = 0.5 * (tc[k - 1] + tc[k]) if k > 0 else tc[k]
                        return ("spike_recovery", onset)
        k = j + 1
    return None


def scan_departures(tc, ys, base, thr, at):
    n = len(tc)
    i = 0
    while i < n:
        if ys[i] - base <= TRIG:
            i += 1
            continue
        # local trigger: the departure must also stand out against the
        # recent level (the baseline wanders), unless it is already large
        # against the global baseline (a slow rise creeping up)
        recent = [ys[k] for k in range(max(0, i - 10), i)
                  if tc[k] >= tc[i] - 7]
        if len(recent) < 3:
            recent = ys[max(0, i - 5):i]
        local = median(recent) if recent else base
        if ys[i] - local <= 0.10 and ys[i] - base <= 0.35:
            i += 1
            continue
        # confirmation pre-conditions: >=6 readings strictly before onset
        # spanning >=10 days (count active readings incl. glitches)
        pre_act = [a for a in at if a < tc[i]]
        if len(pre_act) < 6 or (pre_act[-1] - pre_act[0]) < 10:
            i += 1
            continue
        post5 = ys[i:i + 5]
        if len(post5) < 3 or median(post5) - base <= TRIG:
            i += 1
            continue
        ev = evaluate_candidate(tc, ys, base, i, thr, at)
        if ev == "transient":
            j = i
            while j < n and ys[j] - base > TRIG:
                j += 1
            i = max(j, i + 1)
            continue
        if ev is not None:
            return ev
        i += 1
    return None


def tail_check(tc, ys, base, thr, at):
    """Rule C: a clear upward departure only at the very end."""
    n = len(tc)
    # tail run: walk back from the end allowing a single dip
    j = n - 1
    dips = 0
    while j >= 0:
        if ys[j] - base > TRIG:
            j -= 1
        elif dips == 0 and j > 0 and ys[j - 1] - base > TRIG:
            dips += 1
            j -= 1
        else:
            break
    j += 1
    if j >= n:
        return ("no_change", None)
    tail_count = n - j
    if tail_count < 2:
        return ("no_change", None)
    tail_level = median(ys[j:])
    if tail_level - base < thr:
        return ("no_change", None)
    pre_active = [a for a in at if a < tc[j]]
    if not pre_active:
        return ("no_change", None)
    mid = 0.5 * (pre_active[-1] + tc[j])
    if at[-1] - mid >= 7:
        return ("no_change", None)
    # a decaying tail is a restart transient, not rule C
    m = tail_count
    first = median(ys[j:j + max(1, m // 3)])
    last = median(ys[j + (2 * m) // 3:])
    if first - last > 0.25:
        return ("no_change", None)
    # a return to an earlier high regime does not trigger rule C
    for k in range(0, max(0, j - 4)):
        if abs(median(ys[k:k + 5]) - tail_level) < 0.12:
            return ("no_change", None)
    return ("insufficient_data", None)


def classify(t, v):
    n = len(t)
    active = floor_split(v)
    active = maybe_revert_floor(t, v, active)
    idx = [i for i in range(n) if active[i]]
    # rule A: fewer than 15 active readings (glitches count)
    if len(idx) < 15:
        return ("insufficient_data", None)
    at = [t[i] for i in idx]
    # rule B: active span under 14 days (glitch timestamps count)
    if at[-1] - at[0] < 14:
        return ("insufficient_data", None)
    av = [v[i] for i in idx]
    g = glitch_mask(av)
    clean = [k for k in range(len(idx)) if not g[k]]
    if len(clean) < 8:
        return ("insufficient_data", None)
    tc = [at[k] for k in clean]
    yc = [math.log(av[k]) for k in clean]
    base = baseline_level(tc, yc)
    ys = smooth5(yc)
    # global noise: MAD of residuals around a 15-reading rolling median
    roll = []
    m = len(ys)
    for k in range(m):
        lo = k - 7
        if lo < 0:
            lo = 0
        hi = k + 8
        if hi > m:
            hi = m
        roll.append(median(ys[lo:hi]))
    noise = _mad([ys[k] - roll[k] for k in range(m)])
    thr = max(MIN_SHIFT, NOISE_MULT * noise)
    res = scan_departures(tc, ys, base, thr, at)
    if res is not None:
        return res
    res = short_spike_check(tc, yc, base, at)
    if res is not None:
        return res
    return tail_check(tc, ys, base, thr, at)


def process_case(data):
    ts = data["timestamps"]
    vs = data["values"]
    pairs = sorted(zip(ts, vs))
    t = [float(p[0]) for p in pairs]
    v = [float(p[1]) for p in pairs]
    label, onset = classify(t, v)
    if onset is None:
        return {"label": label, "onset_time": None}
    onset = min(max(onset, t[0]), t[-1])
    return {"label": label, "onset_time": round(onset, 4)}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        path = os.path.join(in_dir, name)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.loads(f.read())
            out = process_case(data)
        except Exception as exc:  # never crash a case outright
            import sys
            print("error on %s: %r" % (name, exc), file=sys.stderr)
            out = {"label": "no_change", "onset_time": None}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
