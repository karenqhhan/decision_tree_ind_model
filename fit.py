import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

appointments = pd.read_csv("clinic_appointments.csv")

X = appointments.drop(columns="no_show")
y = appointments["no_show"].map({"checked-in": 0, "no-show": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

print(f"Training: {len(y_train)} appointments, {y_train.sum()} no-shows")
print(f"Test: {len(y_test)} appointments, {y_test.sum()} no-shows")
v1 = DecisionTreeClassifier(max_depth=3, random_state=42)
v1.fit(X_train, y_train)

print("\nDecision tree (v1)")
print(export_text(v1, feature_names=list(X_train.columns)))

def report_results(name, actual, predicted):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    precision = f"{precision_score(actual, predicted):.1%}" if tp + fp else "N/A"

    print(f"\n{name}")
    print(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
    print(f"Accuracy: {accuracy_score(actual, predicted):.1%}")
    print(f"No-show precision: {precision}")
    print(f"No-show recall: {recall_score(actual, predicted):.1%}")


baseline_predictions = [0] * len(y_test)
report_results("Baseline on test: everyone shows", y_test, baseline_predictions)
report_results("v1 on test", y_test, v1.predict(X_test))
print(f"\nv1 training accuracy: {v1.score(X_train, y_train):.1%}")

def decide_overbooking(appointment):
    row = pd.DataFrame([appointment], columns=X_train.columns)
    prediction = v1.predict(row)[0]
    return "overbook" if prediction == 1 else "hold"


appointment_d = {
    "lead_time_days": 21,
    "prior_no_shows": 1,
    "age": 27,
    "distance_miles": 9.5,
    "sms_reminder": 0,
    "new_patient": 1,
    "appointment_hour": 15,
}

appointment_e = {
    "lead_time_days": 3,
    "prior_no_shows": 0,
    "age": 61,
    "distance_miles": 2.0,
    "sms_reminder": 1,
    "new_patient": 0,
    "appointment_hour": 9,
}

for name, appointment in [("D", appointment_d), ("E", appointment_e)]:
    row = pd.DataFrame([appointment], columns=X_train.columns)
    leaf = v1.apply(row)[0]
    print(f"Appointment {name}: leaf {leaf}, {decide_overbooking(appointment)}")

def clinic_value(actual, predicted):
    _, fp, fn, _ = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return -60 * fp - 120 * fn


baseline_value = clinic_value(y_test, baseline_predictions)
v1_value = clinic_value(y_test, v1.predict(X_test))
test_count = len(y_test)

savings = v1_value - baseline_value
savings_per_appointment = savings / test_count

# Assume 20 appointments per day and 250 clinic days per year.
annual_appointments = 20 * 250

print(f"\nBaseline: ${baseline_value:,.0f} total, ${baseline_value / test_count:,.2f} per appointment")
print(f"v1: ${v1_value:,.0f} total, ${v1_value / test_count:,.2f} per appointment")
print(f"Savings: ${savings:,.0f} total, ${savings_per_appointment:,.2f} per appointment")
print(f"Projected annual savings at {annual_appointments:,} appointments: "
      f"${savings_per_appointment * annual_appointments:,.0f}")


import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(
    v1,
    feature_names=list(X_train.columns),
    class_names=["Show", "No-show"],
    filled=True,
    impurity=False,
    fontsize=10,
    ax=ax,
)
fig.savefig("decision_tree_v1.png", dpi=200, bbox_inches="tight")
plt.close(fig)