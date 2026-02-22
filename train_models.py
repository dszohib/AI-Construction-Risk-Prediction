import joblib
import xgboost as xgb
from sklearn.metrics import classification_report, mean_absolute_error
from data_preprocessing import load_data

X_train, X_test, y_delay_train, y_delay_test, y_cost_train, y_cost_test, scaler = load_data("data/construction_projects.csv")

# Delay model
delay_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)

delay_model.fit(X_train, y_delay_train)
delay_preds = delay_model.predict(X_test)

print("Delay Classification Report")
print(classification_report(y_delay_test, delay_preds))

# Cost overrun model
cost_model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)

cost_model.fit(X_train, y_cost_train)
cost_preds = cost_model.predict(X_test)

print("Cost Overrun MAE:", mean_absolute_error(y_cost_test, cost_preds))

joblib.dump(delay_model, "delay_model.pkl")
joblib.dump(cost_model, "cost_model.pkl")
joblib.dump(scaler, "scaler.pkl")