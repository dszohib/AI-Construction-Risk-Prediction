import pandas as pd
import numpy as np

np.random.seed(42)

def generate_dataset(n_samples=5000):

    data = pd.DataFrame()

    # Core project features
    data["Project_Size_Sqft"] = np.random.randint(1000, 100000, n_samples)
    data["Initial_Budget_Million"] = np.random.uniform(1, 200, n_samples)
    data["Material_Cost_Index"] = np.random.uniform(0.8, 1.5, n_samples)
    data["Labor_Availability_Index"] = np.random.uniform(0.5, 1.0, n_samples)
    data["Weather_Risk_Index"] = np.random.uniform(0.0, 1.0, n_samples)
    data["Contractor_Rating"] = np.random.uniform(1, 5, n_samples)
    data["Equipment_Availability"] = np.random.uniform(0.5, 1.0, n_samples)
    data["Project_Duration_Months"] = np.random.randint(3, 60, n_samples)

    # ---- COST OVERRUN LOGIC ----
    cost_overrun = (
        0.15 * data["Material_Cost_Index"] +
        0.2 * data["Weather_Risk_Index"] +
        0.25 * (1 - data["Labor_Availability_Index"]) +
        0.1 * (1 - data["Equipment_Availability"]) +
        0.05 * (data["Project_Duration_Months"] / 60)
    )

    cost_overrun = cost_overrun * 100
    cost_overrun += np.random.normal(0, 5, n_samples)

    data["Cost_Overrun"] = np.clip(cost_overrun, 0, 100)

    # ---- DELAY LOGIC ----
    delay_score = (
        0.3 * data["Weather_Risk_Index"] +
        0.3 * (1 - data["Labor_Availability_Index"]) +
        0.2 * (1 - data["Equipment_Availability"]) +
        0.1 * (5 - data["Contractor_Rating"]) / 5 +
        0.1 * (data["Project_Duration_Months"] / 60)
    )

    delay_probability = delay_score + np.random.normal(0, 0.05, n_samples)
    data["Delay"] = (delay_probability > 0.5).astype(int)

    return data


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("data/construction_projects.csv", index=False)
    print("Dataset generated successfully.")