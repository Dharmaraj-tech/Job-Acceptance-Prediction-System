# ==========================================================
# Job Acceptance Prediction System (Training Script)
# Auto Download Dataset + Train ML Models
# ==========================================================

import warnings
warnings.filterwarnings("ignore")

import joblib
import pandas as pd

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 70)
print("JOB ACCEPTANCE PREDICTION SYSTEM")
print("=" * 70)

# ==========================================================
# DOWNLOAD DATASET
# ==========================================================

print("\nDownloading Dataset from OpenML...\n")

dataset = fetch_openml(
    name="adult",
    version=2,
    as_frame=True
)

df = dataset.frame.copy()

print("Dataset Downloaded Successfully")
print(df.head())

print("\nDataset Shape :", df.shape)

# ==========================================================
# RENAME TARGET
# ==========================================================

df.rename(columns={"class": "target"}, inplace=True)

# ==========================================================
# CONVERT TARGET TO 0 / 1
# ==========================================================

df["target"] = df["target"].astype(str)

df["target"] = df["target"].apply(
    lambda x: 1 if ">50K" in x else 0
)

# ==========================================================
# CHECK DATATYPES
# ==========================================================

print("\nColumn Types\n")
print(df.dtypes)

# ==========================================================
# IDENTIFY COLUMNS
# ==========================================================

cat_cols = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

num_cols = df.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# remove target from categorical list
if "target" in cat_cols:
    cat_cols.remove("target")

print("\nCategorical Columns")
print(cat_cols)

print("\nNumerical Columns")
print(num_cols)

# ==========================================================
# HANDLE MISSING VALUES
# ==========================================================

cat_imputer = SimpleImputer(
    strategy="most_frequent"
)

num_imputer = SimpleImputer(
    strategy="median"
)

if len(cat_cols) > 0:
    df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

if len(num_cols) > 0:
    df[num_cols] = num_imputer.fit_transform(df[num_cols])

# ==========================================================
# LABEL ENCODING
# ==========================================================

encoders = {}

for col in cat_cols:

    le = LabelEncoder()

    df[col] = le.fit_transform(df[col].astype(str))

    encoders[col] = le

joblib.dump(encoders, "encoder.pkl")

print("\nEncoder Saved")

# ==========================================================
# SPLIT FEATURES
# ==========================================================

X = df.drop("target", axis=1)

y = df["target"]

print("\nFeature Shape :", X.shape)

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==========================================================
# FEATURE SCALING
# ==========================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

joblib.dump(scaler, "scaler.pkl")

print("\nScaler Saved")

# ==========================================================
# MODELS
# ==========================================================

models = {

    "Logistic Regression":

        LogisticRegression(
            max_iter=1000
        ),

    "Decision Tree":

        DecisionTreeClassifier(
            random_state=42
        ),

    "Random Forest":

        RandomForestClassifier(

            n_estimators=200,

            random_state=42

        ),

    "Support Vector Machine":

        SVC(

            probability=True,

            random_state=42

        )

}

best_accuracy = 0

best_model = None

best_name = ""

print("\n")
print("=" * 70)
print("TRAINING MODELS")
print("=" * 70)

for name, model in models.items():

    print("\nTraining :", name)

    model.fit(

        X_train,

        y_train

    )

    prediction = model.predict(

        X_test

    )

    accuracy = accuracy_score(

        y_test,

        prediction

    )

    print(

        "Accuracy :", round(

            accuracy * 100,

            2

        ),

        "%"

    )

    print("\nClassification Report")

    print(

        classification_report(

            y_test,

            prediction

        )

    )

    print("Confusion Matrix")

    print(

        confusion_matrix(

            y_test,

            prediction

        )

    )

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = model

        best_name = name

# ==========================================================
# SAVE BEST MODEL
# ==========================================================

joblib.dump(

    best_model,

    "best_model.pkl"

)

print("\n")
print("=" * 70)

print("BEST MODEL :", best_name)

print(

    "BEST ACCURACY :",

    round(

        best_accuracy * 100,

        2

    ),

    "%"

)

print("=" * 70)

print("\nFiles Saved Successfully")

print("----------------------------")

print("best_model.pkl")

print("scaler.pkl")

print("encoder.pkl")

print("\nTraining Completed Successfully")