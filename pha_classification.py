import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score


df = pd.read_csv("pha_dataset.csv", dtype={"pdes": str, "name": str, "prefix": str})
pha_df = df.dropna(subset=["pha"]).copy()

pha_counts = pha_df["pha"].value_counts()
print(pha_counts)

plt.figure()
plt.bar(pha_counts.index, pha_counts.values)
plt.title("PHA Class Distribution")
plt.xlabel("PHA Category")
plt.ylabel("Number of Asteroids")
plt.tight_layout()
plt.savefig("pha_class_distribution.png")
plt.show()

print(pha_df.isnull().sum())
print(pha_df.duplicated().sum())
print(pha_df.nunique())
print(pha_df.dtypes)
print(pha_df.info())
print(pha_df.shape)
print(pha_df.describe())

unique_counts = pha_df.nunique()
print(unique_counts[unique_counts == 1])
print((pha_df.isnull().sum() / len(pha_df)) * 100)

pha_df = pha_df.drop(columns=["prefix", "name", "spkid", "id", "full_name", "pdes", "orbit_id"])
print(pha_df.columns)

pha_df = pha_df.drop(columns=["sigma_e", "sigma_a", "sigma_q", "sigma_i", "sigma_om", "sigma_w", "sigma_ma", "sigma_ad", "sigma_n", "sigma_tp", "sigma_per", "equinox", "diameter", "albedo", "diameter_sigma", "neo", "moid", "moid_ld", "class", "q"])
print(pha_df.columns)
print(pha_df.shape)

print(pha_df.isnull().sum())
print(pha_df.min())
print(pha_df.max())
print(pha_df.describe())

plt.figure()
pha_df["H"].hist(bins=30)
plt.title("Absolute Magnitude Distribution")
plt.xlabel("Absolute Magnitude (H)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("pha_H_distribution.png")
plt.show()

plt.figure()
pha_df["i"].hist(bins=30)
plt.title("Orbital Inclination Distribution")
plt.xlabel("Inclination (Degrees)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("inclination_distribution.png")
plt.show()

plt.figure()
pha_df["e"].hist(bins=30)
plt.title("Orbital Eccentricity Distribution")
plt.xlabel("Eccentricity")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("eccentricity_distribution.png")
plt.show()

plt.figure()
sns.boxplot(x="pha", y="H", data=pha_df)
plt.title("H vs PHA")
plt.tight_layout()
plt.savefig("h_vs_pha.png")
plt.show()

plt.figure()
sns.boxplot(x="pha", y="e", data=pha_df)
plt.title("Eccentricity vs PHA")
plt.tight_layout()
plt.savefig("eccentricity_vs_pha.png")
plt.show()

print(pha_df.groupby("pha")[["H", "e", "a", "i"]].mean())

correlation = pha_df[["H", "e", "a", "i", "om", "w", "ma"]].corr()
print(correlation)

plt.figure()
sns.heatmap(correlation, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f")
plt.title("PHA Correlation Heatmap")
plt.tight_layout()
plt.savefig("pha_correlation_heatmap.png")
plt.show()

print((pha_df["e"] >= 1).sum())
print((pha_df["a"] <= 0).sum())
print(((pha_df["ma"] < 0) | (pha_df["ma"] > 360)).sum())

print(pha_df[pha_df["e"] >= 1]["pha"].value_counts())
print(pha_df[pha_df["a"] <= 0]["pha"].value_counts())
print(pha_df[(pha_df["ma"] < 0) | (pha_df["ma"] > 360)]["pha"].value_counts())

pha_df = pha_df.drop(columns=["epoch", "epoch_mjd", "epoch_cal", "tp", "tp_cal", "per", "per_y", "ad", "n", "rms"])
print(pha_df.columns)
print(pha_df.shape)

pha_df["om_sin"] = np.sin(np.deg2rad(pha_df["om"]))
pha_df["om_cos"] = np.cos(np.deg2rad(pha_df["om"]))
pha_df["w_sin"] = np.sin(np.deg2rad(pha_df["w"]))
pha_df["w_cos"] = np.cos(np.deg2rad(pha_df["w"]))

pha_df = pha_df.drop(columns=["om", "w", "ma"])
print(pha_df.columns)
print(pha_df.shape)

pha_df["pha"] = pha_df["pha"].map({"Y": 1, "N": 0})
print(pha_df["pha"].value_counts())
print(pha_df["pha"].isnull().sum())

x = pha_df.drop(columns=["pha"])
y = pha_df["pha"]

print(x.shape)
print(y.shape)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.15, random_state=42, stratify=y)

print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)

print(x_train.isnull().sum())
print(x_test.isnull().sum())
print(y_train.isnull().sum())
print(y_test.isnull().sum())

print(y_train.value_counts())
print(y_test.value_counts())


lr_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

rf_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])

ada_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", AdaBoostClassifier(n_estimators=100, random_state=42))
])

lr_balanced_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

rf_balanced_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"))
])

lr_smote_pipeline = ImbPipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("smote", SMOTE(sampling_strategy=0.1, random_state=42)),
    ("model", LogisticRegression(max_iter=1000))
])

rf_smote_pipeline = ImbPipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("smote", SMOTE(sampling_strategy=0.1, random_state=42)),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])

ada_smote_pipeline = ImbPipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("smote", SMOTE(sampling_strategy=0.1, random_state=42)),
    ("model", AdaBoostClassifier(n_estimators=100, random_state=42))
])


lr_pipeline.fit(x_train, y_train)
lr_pred = lr_pipeline.predict(x_test)
print("Logistic Regression completed")

rf_pipeline.fit(x_train, y_train)
rf_pred = rf_pipeline.predict(x_test)
print("Random Forest completed")

ada_pipeline.fit(x_train, y_train)
ada_pred = ada_pipeline.predict(x_test)
print("AdaBoost completed")


lr_balanced_pipeline.fit(x_train, y_train)
lr_balanced_pred = lr_balanced_pipeline.predict(x_test)
print("Balanced Logistic Regression completed")

rf_balanced_pipeline.fit(x_train, y_train)
rf_balanced_pred = rf_balanced_pipeline.predict(x_test)
print("Balanced Random Forest completed")


lr_smote_pipeline.fit(x_train, y_train)
lr_smote_pred = lr_smote_pipeline.predict(x_test)
print("SMOTE Logistic Regression completed")

rf_smote_pipeline.fit(x_train, y_train)
rf_smote_pred = rf_smote_pipeline.predict(x_test)
print("SMOTE Random Forest completed")

joblib.dump(rf_smote_pipeline, "pha_baseline_model.pkl")
print("Backup model saved successfully")

ada_smote_pipeline.fit(x_train, y_train)
ada_smote_pred = ada_smote_pipeline.predict(x_test)
print("SMOTE AdaBoost completed")


print("\nLogistic Regression Evaluation")

lr_accuracy = accuracy_score(y_test, lr_pred)
print("Accuracy:", lr_accuracy)

lr_precision = precision_score(y_test, lr_pred, zero_division=0)
print("Precision:", lr_precision)

lr_recall = recall_score(y_test, lr_pred, zero_division=0)
print("Recall:", lr_recall)

lr_f1 = f1_score(y_test, lr_pred, zero_division=0)
print("F1-score:", lr_f1)

lr_cm = confusion_matrix(y_test, lr_pred)
print("Confusion Matrix:")
print(lr_cm)

lr_prob = lr_pipeline.predict_proba(x_test)[:, 1]

lr_auc = roc_auc_score(y_test, lr_prob)
print("ROC-AUC:", lr_auc)


print("\nRandom Forest Evaluation")

rf_accuracy = accuracy_score(y_test, rf_pred)
print("Accuracy:", rf_accuracy)

rf_precision = precision_score(y_test, rf_pred, zero_division=0)
print("Precision:", rf_precision)

rf_recall = recall_score(y_test, rf_pred, zero_division=0)
print("Recall:", rf_recall)

rf_f1 = f1_score(y_test, rf_pred, zero_division=0)
print("F1-score:", rf_f1)

rf_cm = confusion_matrix(y_test, rf_pred)
print("Confusion Matrix:")
print(rf_cm)

rf_prob = rf_pipeline.predict_proba(x_test)[:, 1]

rf_auc = roc_auc_score(y_test, rf_prob)
print("ROC-AUC:", rf_auc)


print("\nAdaBoost Evaluation")

ada_accuracy = accuracy_score(y_test, ada_pred)
print("Accuracy:", ada_accuracy)

ada_precision = precision_score(y_test, ada_pred, zero_division=0)
print("Precision:", ada_precision)

ada_recall = recall_score(y_test, ada_pred, zero_division=0)
print("Recall:", ada_recall)

ada_f1 = f1_score(y_test, ada_pred, zero_division=0)
print("F1-score:", ada_f1)

ada_cm = confusion_matrix(y_test, ada_pred)
print("Confusion Matrix:")
print(ada_cm)

ada_prob = ada_pipeline.predict_proba(x_test)[:, 1]

ada_auc = roc_auc_score(y_test, ada_prob)
print("ROC-AUC:", ada_auc)


print("\nBalanced Logistic Regression Evaluation")

lr_balanced_accuracy = accuracy_score(y_test, lr_balanced_pred)
print("Accuracy:", lr_balanced_accuracy)

lr_balanced_precision = precision_score(y_test, lr_balanced_pred, zero_division=0)
print("Precision:", lr_balanced_precision)

lr_balanced_recall = recall_score(y_test, lr_balanced_pred, zero_division=0)
print("Recall:", lr_balanced_recall)

lr_balanced_f1 = f1_score(y_test, lr_balanced_pred, zero_division=0)
print("F1-score:", lr_balanced_f1)

lr_balanced_cm = confusion_matrix(y_test, lr_balanced_pred)
print("Confusion Matrix:")
print(lr_balanced_cm)

lr_balanced_prob = lr_balanced_pipeline.predict_proba(x_test)[:, 1]

lr_balanced_auc = roc_auc_score(y_test, lr_balanced_prob)
print("ROC-AUC:", lr_balanced_auc)


print("\nBalanced Random Forest Evaluation")

rf_balanced_accuracy = accuracy_score(y_test, rf_balanced_pred)
print("Accuracy:", rf_balanced_accuracy)

rf_balanced_precision = precision_score(y_test, rf_balanced_pred, zero_division=0)
print("Precision:", rf_balanced_precision)

rf_balanced_recall = recall_score(y_test, rf_balanced_pred, zero_division=0)
print("Recall:", rf_balanced_recall)

rf_balanced_f1 = f1_score(y_test, rf_balanced_pred, zero_division=0)
print("F1-score:", rf_balanced_f1)

rf_balanced_cm = confusion_matrix(y_test, rf_balanced_pred)
print("Confusion Matrix:")
print(rf_balanced_cm)

rf_balanced_prob = rf_balanced_pipeline.predict_proba(x_test)[:, 1]

rf_balanced_auc = roc_auc_score(y_test, rf_balanced_prob)
print("ROC-AUC:", rf_balanced_auc)


print("\nSMOTE Logistic Regression Evaluation")

lr_smote_accuracy = accuracy_score(y_test, lr_smote_pred)
print("Accuracy:", lr_smote_accuracy)

lr_smote_precision = precision_score(y_test, lr_smote_pred, zero_division=0)
print("Precision:", lr_smote_precision)

lr_smote_recall = recall_score(y_test, lr_smote_pred, zero_division=0)
print("Recall:", lr_smote_recall)

lr_smote_f1 = f1_score(y_test, lr_smote_pred, zero_division=0)
print("F1-score:", lr_smote_f1)

lr_smote_cm = confusion_matrix(y_test, lr_smote_pred)
print("Confusion Matrix:")
print(lr_smote_cm)

lr_smote_prob = lr_smote_pipeline.predict_proba(x_test)[:, 1]

lr_smote_auc = roc_auc_score(y_test, lr_smote_prob)
print("ROC-AUC:", lr_smote_auc)


print("\nSMOTE Random Forest Evaluation")

rf_smote_accuracy = accuracy_score(y_test, rf_smote_pred)
print("Accuracy:", rf_smote_accuracy)

rf_smote_precision = precision_score(y_test, rf_smote_pred, zero_division=0)
print("Precision:", rf_smote_precision)

rf_smote_recall = recall_score(y_test, rf_smote_pred, zero_division=0)
print("Recall:", rf_smote_recall)

rf_smote_f1 = f1_score(y_test, rf_smote_pred, zero_division=0)
print("F1-score:", rf_smote_f1)

rf_smote_cm = confusion_matrix(y_test, rf_smote_pred)
print("Confusion Matrix:")
print(rf_smote_cm)

rf_smote_prob = rf_smote_pipeline.predict_proba(x_test)[:, 1]

rf_smote_auc = roc_auc_score(y_test, rf_smote_prob)
print("ROC-AUC:", rf_smote_auc)


print("\nSMOTE AdaBoost Evaluation")

ada_smote_accuracy = accuracy_score(y_test, ada_smote_pred)
print("Accuracy:", ada_smote_accuracy)

ada_smote_precision = precision_score(y_test, ada_smote_pred, zero_division=0)
print("Precision:", ada_smote_precision)

ada_smote_recall = recall_score(y_test, ada_smote_pred, zero_division=0)
print("Recall:", ada_smote_recall)

ada_smote_f1 = f1_score(y_test, ada_smote_pred, zero_division=0)
print("F1-score:", ada_smote_f1)

ada_smote_cm = confusion_matrix(y_test, ada_smote_pred)
print("Confusion Matrix:")
print(ada_smote_cm)

ada_smote_prob = ada_smote_pipeline.predict_proba(x_test)[:, 1]

ada_smote_auc = roc_auc_score(y_test, ada_smote_prob)
print("ROC-AUC:", ada_smote_auc)


classification_results = {
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "AdaBoost",
        "Balanced Logistic Regression",
        "Balanced Random Forest",
        "SMOTE Logistic Regression",
        "SMOTE Random Forest",
        "SMOTE AdaBoost"
    ],
    "Accuracy": [
        lr_accuracy,
        rf_accuracy,
        ada_accuracy,
        lr_balanced_accuracy,
        rf_balanced_accuracy,
        lr_smote_accuracy,
        rf_smote_accuracy,
        ada_smote_accuracy
    ],
    "Precision": [
        lr_precision,
        rf_precision,
        ada_precision,
        lr_balanced_precision,
        rf_balanced_precision,
        lr_smote_precision,
        rf_smote_precision,
        ada_smote_precision
    ],
    "Recall": [
        lr_recall,
        rf_recall,
        ada_recall,
        lr_balanced_recall,
        rf_balanced_recall,
        lr_smote_recall,
        rf_smote_recall,
        ada_smote_recall
    ],
    "F1-score": [
        lr_f1,
        rf_f1,
        ada_f1,
        lr_balanced_f1,
        rf_balanced_f1,
        lr_smote_f1,
        rf_smote_f1,
        ada_smote_f1
    ],
    "ROC-AUC": [
        lr_auc,
        rf_auc,
        ada_auc,
        lr_balanced_auc,
        rf_balanced_auc,
        lr_smote_auc,
        rf_smote_auc,
        ada_smote_auc
    ]
}

classification_comparison_df = pd.DataFrame(classification_results)
print(classification_comparison_df)

classification_sorted_df = classification_comparison_df.sort_values(by="F1-score", ascending=False)
print(classification_sorted_df)

plt.figure(figsize=(12, 6))
plt.bar(classification_sorted_df["Model"], classification_sorted_df["F1-score"])
plt.title("Model Comparison Chart")
plt.xlabel("Model Names")
plt.ylabel("F1-scores")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("model_comparison_performance_chart.png")
plt.show()

for name, accuracy, cm in zip(
    classification_results["Model"],
    classification_results["Accuracy"],
    [lr_cm, rf_cm, ada_cm, lr_balanced_cm,
     rf_balanced_cm, lr_smote_cm, rf_smote_cm, ada_smote_cm]
):
    print(name, accuracy, cm.trace() / cm.sum())


param_grid = {
    "model__n_estimators": [50, 100],
    "model__max_depth": [10, 20],
    "model__min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    estimator=rf_smote_pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="f1",
    n_jobs=1,
    verbose=2
)

grid_search.fit(x_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation F1-score:", grid_search.best_score_)

best_rf_smote_pipeline = grid_search.best_estimator_

best_rf_smote_pred = best_rf_smote_pipeline.predict(x_test)
print(best_rf_smote_pred)

best_rf_smote_prob = best_rf_smote_pipeline.predict_proba(x_test)[:, 1]
print(best_rf_smote_prob)


print("\nTuned SMOTE Random Forest Evaluation")

best_rf_smote_accuracy = accuracy_score(y_test, best_rf_smote_pred)
print("Accuracy:", best_rf_smote_accuracy)

best_rf_smote_precision = precision_score(y_test, best_rf_smote_pred, zero_division=0)
print("Precision:", best_rf_smote_precision)

best_rf_smote_recall = recall_score(y_test, best_rf_smote_pred, zero_division=0)
print("Recall:", best_rf_smote_recall)

best_rf_smote_f1 = f1_score(y_test, best_rf_smote_pred, zero_division=0)
print("F1-score:", best_rf_smote_f1)

best_rf_smote_cm = confusion_matrix(y_test, best_rf_smote_pred)
print("Confusion Matrix:")
print(best_rf_smote_cm)

best_rf_smote_auc = roc_auc_score(y_test, best_rf_smote_prob)
print("ROC-AUC:", best_rf_smote_auc)


print("\nOriginal vs Tuned Model Comparison")

print("Original F1-score:", rf_smote_f1)
print("Tuned F1-score:", best_rf_smote_f1)

print("Original Precision:", rf_smote_precision)
print("Tuned Precision:", best_rf_smote_precision)

print("Original Recall:", rf_smote_recall)
print("Tuned Recall:", best_rf_smote_recall)

print("Original Accuracy:", rf_smote_accuracy)
print("Tuned Accuracy:", best_rf_smote_accuracy)

print("Original ROC-AUC:", rf_smote_auc)
print("Tuned ROC-AUC:", best_rf_smote_auc)

print("Original Confusion Matrix:")
print(rf_smote_cm)

print("Tuned Confusion Matrix:")
print(best_rf_smote_cm)


if best_rf_smote_f1 >= rf_smote_f1:
    final_pha_model = best_rf_smote_pipeline
    print("Tuned SMOTE Random Forest selected")
else:
    final_pha_model = rf_smote_pipeline
    print("Original SMOTE Random Forest selected")

joblib.dump(final_pha_model, "pha_model.pkl")
print("Classification model saved successfully")


loaded_pha_model = joblib.load("pha_model.pkl")

loaded_pha_pred = loaded_pha_model.predict(x_test)
print(loaded_pha_pred)

final_pha_pred = final_pha_model.predict(x_test)

print("Model Verification:", np.array_equal(final_pha_pred, loaded_pha_pred))