
# ============================================================
# BANK STABILITY PREDICTION - COMPLETE PROJECT
# ============================================================

# 1. IMPORT LIBRARIES
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 2. LOAD DATASET
# ============================================================

file_path = "/content/Bank_Stability_Dataset.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(
        f"Dataset not found: {file_path}. "
        "Please upload Bank_Stability_Dataset.csv to Colab."
    )

Bank_Stability = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("\nFirst five rows:")
print(Bank_Stability.head())

print("\nDataset shape:")
print(Bank_Stability.shape)

print("\nDataset information:")
Bank_Stability.info()

print("\nMissing values:")
print(Bank_Stability.isnull().sum())

print("\nDuplicate rows:", Bank_Stability.duplicated().sum())


# ============================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# Target variable distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=Bank_Stability, x="Went_Defunct")
plt.title("Distribution of Bank Stability")
plt.xlabel("Went Defunct")
plt.ylabel("Number of Banks")
plt.tight_layout()
plt.show()


# Numerical columns
numeric_columns = Bank_Stability.select_dtypes(
    include=np.number
).columns

# Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(
    Bank_Stability[numeric_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# Histograms
Bank_Stability[numeric_columns].hist(
    figsize=(14, 10),
    bins=20
)
plt.suptitle("Distribution of Numerical Features")
plt.tight_layout()
plt.show()


# ============================================================
# 4. DATA PREPARATION
# ============================================================

# Make a fresh copy of the original dataset
df = Bank_Stability.copy()

target_column = "Went_Defunct"

# Check whether target column exists
if target_column not in df.columns:
    raise ValueError("Target column 'Went_Defunct' was not found.")

# Remove rows where the target is missing
df = df.dropna(subset=[target_column]).copy()

# Remove extra spaces from target labels
df[target_column] = df[target_column].astype(str).str.strip()

# Remove duplicate rows
df = df.drop_duplicates().copy()

print("\nDataset shape after removing missing target values:")
print(df.shape)

print("\nTarget distribution:")
print(df[target_column].value_counts())


# Separate features and target
X = df.drop(columns=[target_column])
y = df[target_column]


# Encode target variable
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nTarget classes:")
print(label_encoder.classes_)


# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.10,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# ============================================================
# 6. PREPROCESSING
# ============================================================

# Identify numerical and categorical columns
numerical_columns = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()


# Numerical preprocessing:
# 1. Fill missing values using median
# 2. Scale numerical features
numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# Categorical preprocessing:
# 1. Fill missing values using most frequent value
# 2. Convert categories into numerical columns
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# Combine numerical and categorical preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ],
    remainder="drop"
)


# ============================================================
# 7. DEFINE MODELS
# ============================================================

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
        eval_metric="logloss"
    )
}


# ============================================================
# 8. TRAIN AND EVALUATE ALL MODELS
# ============================================================

results = []
trained_models = {}

for model_name, classifier in models.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    # Create a complete pipeline for this model
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    # Train model
    model_pipeline.fit(X_train, y_train)

    # Make predictions
    y_pred = model_pipeline.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, average="weighted", zero_division=0
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=np.arange(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(len(label_encoder.classes_))
    )

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    # Store results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    # Store trained pipeline
    trained_models[model_name] = model_pipeline

    # Save each complete model pipeline
    safe_name = model_name.replace(" ", "_")
    joblib.dump(
        model_pipeline,
        f"/content/{safe_name}_Model.pkl"
    )


# ============================================================
# 9. MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.sort_values(
    by="Accuracy",
    ascending=False
).to_string(index=False))


# Accuracy comparison
plt.figure(figsize=(10, 5))
sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=25)
plt.ylim(0, 1.05)
plt.tight_layout()
plt.show()


# Compare all evaluation metrics
results_melted = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Precision", "Recall", "F1 Score"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(12, 6))
sns.barplot(
    data=results_melted,
    x="Model",
    y="Score",
    hue="Metric"
)
plt.title("Comparison of Model Evaluation Metrics")
plt.xticks(rotation=25)
plt.ylim(0, 1.05)
plt.tight_layout()
plt.show()


# ============================================================
# 10. FEATURE IMPORTANCE
# ============================================================

# Feature importance is available for tree-based models
tree_models = [
    "Random Forest",
    "Decision Tree",
    "Gradient Boosting",
    "XGBoost"
]

for model_name in tree_models:

    model_pipeline = trained_models[model_name]

    classifier = model_pipeline.named_steps["classifier"]
    fitted_preprocessor = model_pipeline.named_steps["preprocessor"]

    feature_names = fitted_preprocessor.get_feature_names_out()
    feature_importances = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": feature_importances
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(15)

    print(f"\nTop features - {model_name}")
    print(importance_df.to_string(index=False))

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature"
    )
    plt.title(f"{model_name} - Feature Importance")
    plt.tight_layout()
    plt.show()


# ============================================================
# 11. DECISION TREE VISUALIZATION
# ============================================================

decision_tree_pipeline = trained_models["Decision Tree"]

decision_tree_model = decision_tree_pipeline.named_steps[
    "classifier"
]

decision_tree_features = (
    decision_tree_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

plt.figure(figsize=(20, 10))

plot_tree(
    decision_tree_model,
    feature_names=decision_tree_features,
    class_names=label_encoder.classes_,
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)

plt.title("Decision Tree Visualization (First 3 Levels)")
plt.tight_layout()
plt.show()


# ============================================================
# 12. SAVE PREPROCESSING AND SUPPORTING FILES
# ============================================================

# Save target label encoder
joblib.dump(
    label_encoder,
    "/content/Bank_Stability_LabelEncoder.pkl"
)

# Save original input column names
joblib.dump(
    X.columns.tolist(),
    "/content/Bank_Stability_Input_Features.pkl"
)

# Save model comparison results
results_df.to_csv(
    "/content/Bank_Stability_Model_Comparison.csv",
    index=False
)


# ============================================================
# 13. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 60)
print("PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nSaved model files:")

for model_name in models.keys():
    safe_name = model_name.replace(" ", "_")
    print(f"/content/{safe_name}_Model.pkl")

print("\nOther saved files:")
print("/content/Bank_Stability_LabelEncoder.pkl")
print("/content/Bank_Stability_Input_Features.pkl")
print("/content/Bank_Stability_Model_Comparison.csv")


# from sklearn.ensemble import VotingClassifier

# # Train the Gradient Boosting model
# gb_model = GradientBoostingClassifier(random_state=42)
# gb_model.fit(X_train, y_train)

# # Train the XGBoost model
# xgb_model = XGBClassifier(random_state=42)
# xgb_model.fit(X_train, y_train)

# # Combine models into a Voting Classifier
# combined_model = VotingClassifier(
#     estimators=[
#         ('gb', gb_model),
#         ('xgb', xgb_model)
#     ],
#     voting='soft'
# )

# # Fit the VotingClassifier on training data
# combined_model.fit(X_train, y_train)

# # Combine models into a Voting Classifier
# combined_model = VotingClassifier(
#     estimators=[
#         ('gb', model),
#         ('xgb', model)
#     ],
#     voting='soft'  # 'soft' uses predicted probabilities
# )

# # Fit the VotingClassifier on training data
# combined_model.fit(X_train, y_train)

# import joblib

# # Save individual models
# joblib.dump(model, 'Gradient_Boosting_Model.pkl')
# joblib.dump(model, 'XGBoosting_Model.pkl')

# # Save combined model
# joblib.dump(combined_model, 'Combined_Model.pkl')
