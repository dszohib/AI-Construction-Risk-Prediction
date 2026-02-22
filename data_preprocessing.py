import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path):

    df = pd.read_csv(path)

    X = df.drop(["Delay", "Cost_Overrun"], axis=1)
    y_delay = df["Delay"]
    y_cost = df["Cost_Overrun"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_delay_train, y_delay_test, y_cost_train, y_cost_test = train_test_split(
        X_scaled,
        y_delay,
        y_cost,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_delay_train, y_delay_test, y_cost_train, y_cost_test, scaler