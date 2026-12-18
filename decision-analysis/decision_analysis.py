import numpy as np
import pandas as pd

df = (
    pd.read_csv("test_predictions.csv")
    .sort_values("encounter_id")
    .reset_index(drop=True)
)
prior_utilization = pd.read_csv(
    "diabetes_model.csv",
    usecols=["encounter_id", "number_inpatient"],
)

df = df.merge(
    prior_utilization,
    on="encounter_id",
    how="left",
    validate="one_to_one",
)

utilization_column = "number_inpatient"
if utilization_column not in df.columns:
    raise ValueError(
        "The prior-utilization policy needs number_inpatient. "
        "Merge that column into df using encounter_id."
    )
if df[utilization_column].isna().any():
    raise ValueError("Some test encounters are missing prior inpatient utilization.")

model_columns = {
    "Logistic regression": "p_logreg",
    "Random forest": "p_rf",
    "Gradient boosting": "p_gbm",
}

#Each tuple is (capacity, readmission cost, follow-up cost).
settings = {
    "Limited": (500, 16000, 200),
    "Base": (1000, 16000, 200),
    "Expanded": (2000, 16000, 200),
}

#Each tuple is the proportional risk reduction for the low, middle, and high risk groups, respectively.
scenarios = {
    "Equal effectiveness": (0.25, 0.25, 0.25),
    "Higher risk responds more": (0.10, 0.25, 0.40),
    "Highest risk responds less": (0.10, 0.50, 0.05),
}

#Use one shared starting risk for evaluating every model's selections.
p_star = df["p_gbm"]
middle_cutoff, high_cutoff = p_star.quantile([0.50, 0.80])


def effectiveness_by_risk(risk, rates):
    low, middle, high = rates
    return np.select(
        [risk >= high_cutoff, risk >= middle_cutoff],
        [high, middle],
        default=low,
    )


def expected_net_benefit(probabilities, prop_risk_reduction,
                         readmission_cost, intervention_cost):
    return (
        probabilities * prop_risk_reduction * readmission_cost
        - intervention_cost
    )

results = []
baseline_readmissions = p_star.sum()
n_simulations = 1_000
rng = np.random.default_rng(42)
baseline_risk = p_star.to_numpy()
simulation_results = []
for setting_name, (capacity, readmission_cost, intervention_cost) in settings.items():
    utilization_indices = df[utilization_column].nlargest(capacity).index

    for scenario_name, rates in scenarios.items():
        simulator_effect = effectiveness_by_risk(p_star, rates)
        risk_reduction_if_selected = p_star * simulator_effect

        #Each policy gets one entry per encounter.
        #The random policy uses its exact probability of selecting each row.
        allocations = {
            ("No additional follow-up", "Shared"): np.zeros(len(df)),
            ("Random allocation", "Shared"): np.full(len(df), capacity / len(df)),
            ("Prior inpatient utilization", "Shared"): df.index.isin(
                utilization_indices
            ),
        }

        for model_name, probability_column in model_columns.items():
            p_hat = df[probability_column]
            assumed_effect = effectiveness_by_risk(p_hat, rates)

            scores = expected_net_benefit(
                p_hat, assumed_effect, readmission_cost, intervention_cost
            )

            highest_risk = p_hat.nlargest(capacity).index
            highest_benefit = scores[scores > 0].nlargest(capacity).index

            allocations[("Predicted risk", model_name)] = df.index.isin(highest_risk)
            allocations[("Expected net benefit", model_name)] = df.index.isin(
                highest_benefit
            )

        for (policy, model), followup in allocations.items():
            slots_used = int(round(followup.sum()))
            avoided = (followup * risk_reduction_if_selected).sum()
            expected_readmissions = baseline_readmissions - avoided
            followup_cost = slots_used * intervention_cost

            results.append({
                "setting": setting_name,
                "scenario": scenario_name,
                "policy": policy,
                "model": model,
                "slots_used": slots_used,
                "expected_readmissions": expected_readmissions,
                "expected_readmissions_avoided": avoided,
                "followup_cost": followup_cost,
                "expected_total_cost": (
                    expected_readmissions * readmission_cost + followup_cost
                ),
                "expected_net_benefit": avoided * readmission_cost - followup_cost,
            })

        risk_with_followup = baseline_risk * (1 - simulator_effect)
        random_key = ("Random allocation", "Shared")

        #The other policies have fixed selections for this scenario.
        fixed_masks = {
            key: followup.astype(bool)
            for key, followup in allocations.items()
            if key != random_key
        }

        baseline_counts = np.zeros(n_simulations, dtype=int)
        avoided_counts = {
            key: np.zeros(n_simulations, dtype=int)
            for key in allocations
        }

        for rep in range(n_simulations):
            draws = rng.random(len(df))
            readmitted_without_followup = draws < baseline_risk
            readmitted_with_followup = draws < risk_with_followup

            baseline_counts[rep] = readmitted_without_followup.sum()

            #Count a prevention when follow-up changes the outcome from 1 to 0.
            prevented_if_selected = (
                readmitted_without_followup & ~readmitted_with_followup
            )

            for key, selected in fixed_masks.items():
                avoided_counts[key][rep] = (
                    prevented_if_selected & selected
                ).sum()
            #Draw a new random allocation in every repetition.
            random_indices = rng.choice(len(df), size=capacity, replace=False)
            avoided_counts[random_key][rep] = (
                prevented_if_selected[random_indices].sum()
            )

        for (policy, model), avoided in avoided_counts.items():
            slots_used = int(round(allocations[(policy, model)].sum()))
            followup_cost = slots_used * intervention_cost

            readmissions = baseline_counts - avoided
            total_cost = readmissions * readmission_cost + followup_cost
            net_benefit = avoided * readmission_cost - followup_cost

            simulation_results.append({
                "setting": setting_name,
                "scenario": scenario_name,
                "policy": policy,
                "model": model,
                "sim_mean_readmissions": readmissions.mean(),
                "sim_mean_avoided": avoided.mean(),
                "sim_avoided_p025": np.quantile(avoided, 0.025),
                "sim_avoided_p975": np.quantile(avoided, 0.975),
                "sim_mean_total_cost": total_cost.mean(),
                "sim_mean_net_benefit": net_benefit.mean(),
                "sim_net_benefit_p025": np.quantile(net_benefit, 0.025),
                "sim_net_benefit_p975": np.quantile(net_benefit, 0.975),
            })
results = pd.DataFrame(results)
assert len(results) == 81

base_equal = results[
    (results["setting"] == "Base")
    & (results["scenario"] == "Equal effectiveness")
]
print(base_equal.round(2).to_string(index=False))
base_highest_risk_less = results[
    (results["setting"] == "Base")
    & (results["scenario"] == "Highest risk responds less")
]

print(base_highest_risk_less.round(2).to_string(index=False))
comparison = results.merge(
    pd.DataFrame(simulation_results),
    on=["setting", "scenario", "policy", "model"],
    validate="one_to_one",
)

comparison.to_csv("policy_comparison.csv", index=False)
print(f"\nSaved {len(comparison)} rows to policy_comparison.csv")

#Sensitivity checks for GBM net-benefit allocation in the Base setting.
capacity, readmission_cost, followup_cost = settings["Base"]
rates = scenarios["Highest risk responds less"]

#Hold the simulator fixed for all four checks.
simulator_effect = effectiveness_by_risk(p_star, rates)
simulator_risk_reduction = p_star * simulator_effect

#Lower the risk estimates seen by the policy only.
underestimated_risk = p_star**2

#Each test specifies the risk, effect, and follow-up cost used by the policy.
checks = {
    "Reference": (p_star, simulator_effect, followup_cost),
    "Wrong effectiveness": (p_star, 0.25, followup_cost),
    "Underestimated risk": (
        underestimated_risk,
        effectiveness_by_risk(underestimated_risk, rates),
        followup_cost,
    ),
    "Higher follow-up cost": (p_star, simulator_effect, 400),
}

check_results = []

for label, (policy_risk, policy_effect, cost) in checks.items():
    scores = expected_net_benefit(
        policy_risk, policy_effect, readmission_cost, cost
    )
    selected = scores[scores > 0].nlargest(capacity).index

    #Evaluate the selected encounters using the simulator's risks and effects.
    slots_used = len(selected)
    avoided = simulator_risk_reduction.loc[selected].sum()
    net_benefit = avoided * readmission_cost - slots_used * cost

    check_results.append({
        "test": label,
        "slots_used": slots_used,
        "expected_readmissions_avoided": avoided,
        "expected_net_benefit": net_benefit,
    })

sensitivity = pd.DataFrame(check_results)
sensitivity.to_csv("policy_sensitivity.csv", index=False)
print(sensitivity.round(2).to_string(index=False))
