import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# 1. Create dummy data
data = {
    'years_experience': [1, 2, 3, 4, 5, 8, 10],
    'education_level': [0, 0, 1, 1, 2, 2, 3], # 0:High School, 1:Bachelor, 2:Master, 3:PhD
    'salary': [30000, 35000, 50000, 60000, 80000, 120000, 150000]
}
df = pd.DataFrame(data)

# 2. Train model
X = df[['years_experience', 'education_level']]
y = df['salary']
model = LinearRegression()
model.fit(X, y)

# 3. Save model
joblib.dump(model, 'model.joblib')
print("Model saved as 'model.joblib'")