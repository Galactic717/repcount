"""Compare counted reps with hand labels."""


def match_reps(predicted, labeled, tolerance: float):
    """Match predicted rep times to labeled rep times, one to one.

    Both lists hold times in seconds (the bottom of each rep). A predicted rep is a true
    positive if an unused label lies within `tolerance` seconds; the closest one is taken.
    Matching by time, not only comparing totals, keeps one missed rep and one extra rep
    from cancelling out. Returns (true_positives, false_positives, false_negatives).
    """
    unused = list(labeled)
    tp = 0
