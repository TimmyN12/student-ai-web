
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def give_advice(student):
    
    advice = []

    if student[0] < 5:
        advice.append("Increase study hours to at least 6–8 per week.")

    if student[1] < 60:
        advice.append("Improve attendance. Aim for 75%+.")

    if student[2] < 60 or student[3] < 60:
        advice.append("Focus more on assignments and test preparation.")

    if student[4] == 1:
        advice.append("Get academic support due to past failures.")

    if not advice:
        advice.append("Great work! Keep your current study habits.")

    return advice

# -----------------------------
# 1. Create Sample Dataset
# -----------------------------
data = {
    "study_hours": [2,4,6,8,10,12,1,3,5,7,9,11,2,6,8,4,10,12,3,7],
    "attendance": [40,55,65,75,85,90,30,50,60,70,80,88,45,68,78,52,83,92,48,72],
    "assignment_avg": [35,50,60,68,75,82,28,45,58,65,72,80,40,62,70,48,78,85,42,66],
    "test_avg": [30,48,58,65,72,80,25,42,55,62,70,78,38,60,68,45,75,82,40,64],
    "failed_before": [1,1,0,0,0,0,1,1,0,0,0,0,1,0,0,1,0,0,1,0],
    "pass": [0,0,1,1,1,1,0,0,1,1,1,1,0,1,1,0,1,1,0,1]
}


df = pd.DataFrame(data)

# -----------------------------
# 2. Split Data
# -----------------------------
X = df.drop("pass", axis=1)
y = df["pass"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -----------------------------
# 3. Train Model
# -----------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -----------------------------
# 4. Test Model
# -----------------------------
print("\n--- Student Performance Checker ---")

study = float(input("Study hours per week: "))
att = float(input("Attendance (%): "))
assign = float(input("Assignment average (%): "))
test = float(input("Test average (%): "))
failed = int(input("Failed before? (1=Yes, 0=No): "))

student = np.array([[study, att, assign, test, failed]])

prediction = model.predict(student)

print("\n--- Result ---")

if prediction[0] == 1:
    print("Prediction: Likely to PASS ✅")
else:
    print("Prediction: AT RISK ⚠️")

advice = give_advice(student[0])

print("\nStudy Advice:")
for tip in advice:
    print("-", tip)

    from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5)

print("\nCross Validation Scores:", scores)
print("Average Score:", scores.mean())

import joblib

joblib.dump(model, "student_model.pkl")
print("Model saved successfully!")



