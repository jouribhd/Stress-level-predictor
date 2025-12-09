import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ----------------------------
# 1️⃣ Load dataset & Reads it
# ----------------------------
df = pd.read_csv("new_student_stress.csv")
df.columns = df.columns.str.strip()  # Remove spaces in column names



# ----------------------------
# 2️⃣ Encode target label
# ----------------------------
le = LabelEncoder()
df["Stress_Level"] = le.fit_transform(df["Stress_Level"])  # Converts Low/Moderate/High to numeric 0/1/2



# ----------------------------
# 3️⃣ Numeric columns
# ----------------------------
X = df.drop("Stress_Level", axis=1)  # It drops the target column 'stress level' from the column to only have features.
y = df["Stress_Level"]               # Here you select only the target column (StressLevel) that you want the model to predict.

     #bcs Machine learning algorithms need: X → input data (features) , y → output data (labels)



# ----------------------------
# 4️⃣ Save feature names as 'x'
# ----------------------------
feature_names = X.columns
with open("models/feature_names.sav", "wb") as f:
    pickle.dump(feature_names, f)



# ----------------------------
# 5️⃣ Scale numeric features
# ----------------------------
scaler = StandardScaler()                                #using stanard scaler to scale our data because machine learning algorithms are sensitive to the features magnitudes being different meaning the number are too big or  small differently from eachother.
X_scaled = scaler.fit_transform(X)                       #Scaling them makes the model treat features equally, so it doesn’t get biased toward large-magnitude features.

with open("models/stress_scaler.sav", "wb") as f:        #saving the scaleer for later use.
    pickle.dump(scaler, f)



# ----------------------------
# 6️⃣ Train/test split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)



# ----------------------------
# 7️⃣ Train Random Forest Classifier
# ----------------------------
model = RandomForestClassifier(n_estimators=200, random_state=42)          #RFC is a machine learning model class that creates an object to learn patterns by looking at features(x) and labels (Y 'stress level') in the dataset and combines them in a forest then it predicts by taking the new features (x's) from user input and for each feature it votes for a stress level and the most votes wins.
model.fit(X_train, y_train)                                                #that object is called a model here it is training how we said it does fo8.



# ----------------------------
# 8️⃣ Evaluate model
# ----------------------------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))




# ----------------------------
# 9️⃣ Save trained model
# ----------------------------
with open("models/stress_model.sav", "wb") as f:
    pickle.dump(model, f)




# ----------------------------
# 🔟 Save label encoder
# ----------------------------
with open("models/stress_label_encoder.sav", "wb") as f:
    pickle.dump(le, f)

print("✅ Training complete. Model, scaler, feature names, and label encoder saved!")
