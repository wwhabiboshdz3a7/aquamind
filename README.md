# AquaMind — Smart Water Remineralization Advisor

Building AI course project

## Summary

AquaMind predicts the optimal water remineralization recipe for hydroponic systems based on source water quality and crop type. It helps hydroponic farm operators in arid regions (GCC, North Africa) turn unpredictable local water into consistent, high-yield growing conditions.

## Background

Hydroponic systems depend entirely on precisely balanced nutrient-rich water, but source water quality varies enormously across regions — especially in the Gulf and North Africa, where desalinated or brackish water is common and mineral content shifts by location, season, and even by delivery batch. Getting remineralization wrong means stunted growth, nutrient lockout, or crop loss. Formulating the right recipe for each new water source currently requires expert knowledge that is slow and expensive to scale.

* Problem 1: source water composition varies unpredictably from one site to another
* Problem 2: manual expert formulation does not scale as the number of farm sites grows
* Problem 3: a suboptimal recipe directly reduces crop yield and increases operating costs

My personal motivation comes from working on turnkey hydroponic installations for clients in arid regions, where water remineralization is the single most important technical differentiator — and today it still relies almost entirely on manual expert judgment.

## How is it used?

A technician or farm operator inputs a standard water quality report (Ca, Mg, K, Na, EC, pH...) together with the crop being grown. AquaMind returns a recommended remineralization recipe: which mineral additives to use and in what quantity, before the system is set up or whenever the water source changes.

The users are:
* the technical team of the hydroponics provider, at installation time
* semi-technical client operators, for periodic re-checks when water quality shifts

The tool is used at the setup stage of a new installation and then periodically during operation. Recommendations are always reviewed by a human expert before being applied at scale, since a wrong recipe has real financial and crop consequences.

## Data sources and AI methods

The data comes from three sources:

| Data | Source |
| ----------- | ----------- |
| Source water lab analyses (Ca, Mg, K, Na, EC, pH) | collected on-site per client |
| Target nutrient profiles per crop and growth stage | published hydroponic guidelines |
| Past recipes and their yield outcomes | pilot farm sites (collected internally) |

The first AI method used is the **k-nearest neighbors** technique from this course: a new water profile is compared, using Euclidean distance, to a database of past water profiles for which a successful recipe is already known. The recipe of the most similar past case is recommended. This is simple, explainable, and works even with a small dataset.

A minimal working demo (see `demo.py` in this repository):

```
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
    return np.sqrt(sum((ai - bi)**2 for ai, bi in zip(a, b)))

def recommend(new_water):
    distances = [dist(profile, new_water) for profile in water_profiles]
    nearest = np.argmin(distances)
    return recipes[nearest]

# a new client site sends its water analysis:
new_site = [85, 28, 5, 45, 0.65, 7.3]
print("Recommended recipe:", recommend(new_site))
```

As more site data accumulates, this can evolve into a **regression model** that directly predicts additive quantities (grams per liter of each mineral) instead of copying a past recipe, using the linear regression techniques covered in the course.

## Challenges

AquaMind does not replace on-the-ground agronomic expertise: ambient temperature, humidity, and cultivar-specific variations still require human judgment. Its recommendations are only as good as the historical dataset — early on, with few past cases, suggestions may be only marginally better than existing expert heuristics. There is also an ethical/operational risk of over-trusting an automated recommendation in a live agricultural system where a wrong recipe destroys crops; human validation must remain in the loop.

## What next?

* Grow the dataset: each new site's water report and yield outcome improves the model
* Move from k-NN recipe lookup to regression predicting exact additive quantities
* Extend recommendations across the full crop growth cycle, not only initial setup
* Integrate with on-site EC/pH sensors for continuous monitoring and adjustment
* Validate the model with a hydroponics agronomist against measured yield outcomes

To move on I would need: more field data from pilot sites, and collaboration with an agronomist to validate recommendations scientifically.

## Acknowledgments

* AI methods (nearest neighbor classification, Euclidean distance, linear regression) adapted from the [Building AI course](https://buildingai.elementsofai.com/) by University of Helsinki and Reaktor
* Hydroponic nutrient target values inspired by publicly available hydroponic growing guidelines
* All code in this repository is my own original work, released under the MIT license
