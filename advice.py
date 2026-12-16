"""Sleep report, tips and smart alarm. Plain rules on top of the model's stage timeline.

Everything here takes `pred`: one stage number per 30-second window
(0 Wake, 1 N1, 2 N2, 3 N3, 4 REM). Nothing needs TensorFlow, so it is easy to test.
These are general, educational rules - not medical advice.
"""
import numpy as np

WIN_MIN = 0.5          # one window = 0.5 minutes
STAGES = ["Wake", "N1", "N2", "N3", "REM"]


def _runs(mask):
    """Lengths and start positions of consecutive True stretches in a boolean array."""
    padded = np.concatenate([[0], mask.astype(int), [0]])
    change = np.diff(padded)
    starts, ends = np.where(change == 1)[0], np.where(change == -1)[0]
    return starts, ends


def sleep_period(pred, min_run=10):
    """Main sleep period: from the first to the last stretch of at least 5 minutes (10 windows) of sleep.
    Recordings can include hours of waking time before and after, which we do not count as sleep."""
    starts, ends = _runs(np.asarray(pred) != 0)
    keep = [(s, e) for s, e in zip(starts, ends) if e - s >= min_run]
    if not keep:
        return None
    return keep[0][0], keep[-1][1]          # window indices [start, end)


def sleep_stats(pred):
    pred = np.asarray(pred)
    period = sleep_period(pred)
    if period is None:
        return None
    s, e = period
    seg = pred[s:e]
    span = len(seg) * WIN_MIN                               # minutes from falling asleep to final waking
    minutes = np.bincount(seg, minlength=5) * WIN_MIN       # minutes in each stage
    asleep = span - minutes[0]
    w_starts, w_ends = _runs(seg == 0)
    awakenings = int(sum(1 for a, b in zip(w_starts, w_ends) if b - a >= 2))   # awake for 1 minute or more
    rem_latency = None
    for a, b in zip(*_runs(seg == 4)):
        if b - a >= 3:                                       # first REM stretch of 1.5 min or more
            rem_latency = a * WIN_MIN
            break
    share = lambda m: m / asleep * 100 if asleep > 0 else 0.0
    return {
        "onset_min": s * WIN_MIN, "wake_min": e * WIN_MIN, "span": span,
        "asleep": asleep, "awake_in_sleep": minutes[0], "efficiency": asleep / span * 100,
        "awakenings": awakenings, "rem_latency": rem_latency,
        "n1_pct": share(minutes[1]), "n2_pct": share(minutes[2]),
        "n3_pct": share(minutes[3]), "rem_pct": share(minutes[4]),
        "light_pct": share(minutes[1] + minutes[2]),
    }


def recommendations(st):
    """Rule-based tips and product *types* (not brands) from the sleep statistics."""
    tips, products = [], []
    hours = st["asleep"] / 60

    if hours < 7:
        tips.append(("A short night", f"You slept about {hours:.1f} hours. Most adults do best with 7 to 9. "
                     "Try a fixed bedtime and wake time, even at weekends."))
        products += [("Blackout curtains or a sleep mask", "A darker room makes it easier to fall asleep and stay asleep."),
                     ("Sunrise (light) alarm clock", "Waking gradually with light is gentler than a sudden alarm.")]
    if st["efficiency"] < 85:
        tips.append(("Lots of time awake in bed", f"About {100 - st['efficiency']:.0f}% of your sleep period was spent awake. "
                     "Caffeine after midday, late screens and irregular hours often play a part."))
        products.append(("White-noise machine or ear plugs", "Steady background sound hides sudden noises that wake you."))
    if st["awakenings"] >= 6:
        tips.append(("Broken sleep", f"The model found about {st['awakenings']} separate awakenings. "
                     "Check the room for noise, light and temperature."))
        products.append(("Fan or room thermometer", "A cool bedroom, around 18 to 20 degrees C, helps sleep stay unbroken."))
    if st["n3_pct"] < 13:
        tips.append(("Less deep sleep than typical", f"Deep sleep was about {st['n3_pct']:.0f}% of your night (typical for healthy adults: 13 to 23%). "
                     "Regular exercise earlier in the day and avoiding alcohol close to bedtime tend to help."))
    if st["rem_pct"] < 18:
        tips.append(("Less dream (REM) sleep than typical", f"REM was about {st['rem_pct']:.0f}% of your sleep (typical: 20 to 25%). "
                     "Short nights and alcohol both cut REM sleep."))
    if not tips:
        tips.append(("A healthy-looking pattern", "Length, continuity and the balance of stages all look typical. Keep your routine steady."))

    seen, unique = set(), []
    for name, why in products:
        if name not in seen:
            seen.add(name)
            unique.append((name, why))
    return tips, unique[:4]


# lower = lighter sleep = easier to wake from
LIGHTNESS = {0: 0, 1: 1, 2: 2, 4: 3, 3: 4}


def best_wake_time(pred, target_min, window_min=30):
    """Best moment to wake: the lightest sleep in the `window_min` minutes before the target time."""
    pred = np.asarray(pred)
    last = len(pred) - 1
    t = min(max(int(round(target_min / WIN_MIN)), 0), last)
    lo = max(0, t - int(window_min / WIN_MIN))
    best = min(range(lo, t + 1), key=lambda i: (LIGHTNESS[int(pred[i])], -i))   # lightest, then latest
    return {
        "best_min": best * WIN_MIN, "best_stage": int(pred[best]),
        "target_stage": int(pred[t]), "minutes_early": (t - best) * WIN_MIN,
    }
