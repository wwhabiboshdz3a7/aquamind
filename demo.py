# AquaMind demo — k-nearest neighbor recipe recommendation
# Building AI course project

import numpy as np

# past water profiles: [Ca mg/L, Mg mg/L, K mg/L, Na mg/L, EC mS/cm, pH]
water_profiles = np.array([
    [80, 25, 5, 40, 0.6, 7.2],
    [20, 5, 2, 120, 1.1, 7.8],
    [150, 60, 8, 30, 0.9, 7.0],
    [10, 3, 1, 200, 1.6, 8.1],
    [95, 35, 6, 55, 0.7, 7.4],
])

# the remineralization recipe that worked for each profile
recipes = [
    "CalMag 0.4 g/L + KNO3 0.6 g/L",
    "CaCl2 0.8 g/L + MgSO4 0.5 g/L + KNO3 0.7 g/L",
    "KNO3 0.5 g/L only (water already mineral-rich)",
    "CaCl2 1.0 g/L + MgSO4 0.6 g/L + acid pH-down",
    "CalMag 0.3 g/L + KNO3 0.6 g/L",
]


def dist(a, b):
    """Euclidean distance between two water profiles."""
    return np.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def recommend(new_water):
    """Recommend the recipe of the most similar known water profile."""
    distances = [dist(profile, new_water) for profile in water_profiles]
    nearest = np.argmin(distances)
    return recipes[nearest]


if __name__ == "__main__":
    # a new client site sends its water analysis:
    new_site = [85, 28, 5, 45, 0.65, 7.3]
    print("New site water profile:", new_site)
    print("Recommended recipe:", recommend(new_site))
