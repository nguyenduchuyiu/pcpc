"""Coralscapes label grouping for point-level bleaching classification.

Main task:
    queried point label y_p ∈ {0: non-bleached living coral, 1: bleached coral}

Mask prompt:
    coral tissue prior = alive coral + bleached coral.

Dead coral is deliberately not included in the positive coral-tissue mask for this
bleaching task. You can use it later as hard negatives, but this prototype keeps
training minimally focused on alive vs bleached points.
"""

ALIVE_IDS = [6, 17, 22, 25, 27, 28, 31, 34, 36]
BLEACHED_IDS = [4, 16, 19, 33]
DEAD_IDS = [3, 20, 23, 32, 37]

CORAL_TISSUE_IDS = ALIVE_IDS + BLEACHED_IDS
IGNORE_IDS = DEAD_IDS

ID_TO_POINT_CLASS = {i: 0 for i in ALIVE_IDS}
ID_TO_POINT_CLASS.update({i: 1 for i in BLEACHED_IDS})

CLASS_NAMES = ["non_bleached", "bleached"]
