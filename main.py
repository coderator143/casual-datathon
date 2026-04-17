import pandas as pd

df = pd.read_csv("data/synthetic_injection_molding_demo.csv")

print(df.head())

features = [
    "mold_temperature_c",
    "cooling_time_s",
    "injection_pressure_bar",
    "hold_pressure_bar",
    "screw_speed_rpm",
    "barrel_temperature_c",
    "dryer_dewpoint_c",
    "maintenance_days_since_last",
    "ambient_humidity_pct"
]

target = "scrap_rate_pct"

X = df[features]
y = df[target]

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X, y)

for f, w in zip(features, model.coef_):
    print(f"{f}: {w}")

sample = X.iloc[0].copy()

# simulate change
sample["cooling_time_s"] += 2
sample["mold_temperature_c"] -= 5

predicted_scrap = model.predict(sample.to_frame().T)[0]

print("New predicted scrap:", predicted_scrap)

best_scrap = float("inf")
best_config = None

for temp in range(50, 80, 5):  # realistic range
    for cooling in range(15, 25, 2):
        test = X.iloc[0].copy()
        test["mold_temperature_c"] = temp
        test["cooling_time_s"] = cooling
        
        pred = model.predict(test.to_frame().T)[0]
        
        if pred < best_scrap:
            best_scrap = pred
            best_config = (temp, cooling)

print("Best config:", best_config)
print("Lowest scrap:", best_scrap)

importance = sorted(zip(features, model.coef_), key=lambda x: abs(x[1]), reverse=True)

print("\nRanked importance:")
for f, w in importance:
    print(f"{f}: {w}")

baseline = X.iloc[0]
baseline_scrap = model.predict(baseline.to_frame().T)[0]

optimized = baseline.copy()
optimized["mold_temperature_c"] = 50
optimized["cooling_time_s"] = 23

optimized_scrap = model.predict(optimized.to_frame().T)[0]

improvement_pct = ((baseline_scrap - optimized_scrap) / baseline_scrap) * 100
print("Improvement %:", improvement_pct)

print("\nBaseline scrap:", baseline_scrap)
print("Optimized scrap:", optimized_scrap)
print("Improvement:", baseline_scrap - optimized_scrap)

import matplotlib.pyplot as plt

plt.scatter(df["mold_temperature_c"], df["scrap_rate_pct"])
plt.xlabel("Mold Temperature")
plt.ylabel("Scrap Rate")
plt.title("Temp vs Scrap")
plt.show()

# dag analysis
from dowhy import CausalModel

causal_graph = """
digraph {
    part_weight -> cooling_time_s;
    part_weight -> scrap_rate_pct;
    cooling_time_s -> scrap_rate_pct;
}
"""

model = CausalModel(
    data=df,
    treatment="cooling_time_s",
    outcome="scrap_rate_pct",
    graph=causal_graph
)

identified_estimand = model.identify_effect()
print(identified_estimand)

estimate = model.estimate_effect(
    identified_estimand,
    method_name="backdoor.linear_regression"
)

print("Causal Effect of cooling_time:", estimate.value)

from sklearn.linear_model import LinearRegression

# Naive (WRONG)
naive_model = LinearRegression()
naive_model.fit(df[["cooling_time_s"]], df["scrap_rate_pct"])

print("Naive Effect:", naive_model.coef_[0])

refute = model.refute_estimate(
    identified_estimand,
    estimate,
    method_name="placebo_treatment_refuter"
)

print(refute)

print(estimate.get_confidence_intervals())