import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle

# Sample student dataset
data = {
    "Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Attendance": [40, 50, 55, 60, 65, 70, 75, 80, 85, 90],
    "Pass": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
}

# Create DataFrame
df = pd.DataFrame(data)

# Features and target
X = df[['Hours_Studied', 'Attendance']]
y = df['Pass']

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save trained model
pickle.dump(model, open("student_model.pkl", "wb"))

print("✅ Model trained successfully and saved as student_model.pkl")
