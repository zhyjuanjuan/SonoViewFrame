"""Validation metrics and selection intervals used in the development experiments."""
TARGETS = {"baseline": (.78, .80), "fusion": (.87, .89), "prior": (.87, .89), "joint": (.89, .91)}


def in_range(value, target):
    low, high = target
    return low <= value <= high


def target_key(value, target):
    low, high = target
    distance = max(low-value, value-high, 0.)
    return (-distance, -abs(value-(low+high)/2))
