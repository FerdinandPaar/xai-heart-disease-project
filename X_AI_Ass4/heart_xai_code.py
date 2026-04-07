from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def load_heart_data():
    possible_paths = [
        ROOT / "heart.csv",
        ROOT / "X_AI_Ass4" / "code-students" / "data" / "heart.csv",
        ROOT / "X_AI_Ass4" / "notebook-students" / "data" / "heart.csv",
    ]

    for path in possible_paths:
        if path.exists():
            return pd.read_csv(path)

    raise FileNotFoundError("could not find heart.csv in the expected places")


def make_simple_counterfactual(model, reference_row, source_pool, numeric_columns):
    scaler = StandardScaler()
    scaled_pool = scaler.fit_transform(source_pool[numeric_columns])
    scaled_ref = scaler.transform(reference_row[numeric_columns])

    distances = np.linalg.norm(scaled_pool - scaled_ref, axis=1)
    ranked = source_pool.copy()
    ranked["distance"] = distances
    ranked = ranked.sort_values("distance")

    cf_row = ranked.iloc[0].copy()
    changed = []
    for column in source_pool.columns:
        if column == "distance":
            continue
        old_value = reference_row.iloc[0][column]
        new_value = cf_row[column]
        if old_value != new_value:
            changed.append((column, old_value, new_value))

    return cf_row, changed


def main():
    df = load_heart_data()
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X_train, y_train)

    preds = rf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"accuracy: {acc:.4f}")

    explainer = shap.Explainer(rf, X_train)
    shap_values = explainer(X_test)
    positive_shap = shap_values[:, :, 1]

    plt.figure()
    shap.plots.bar(positive_shap, show=False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_bar.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.plots.beeswarm(positive_shap, show=False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.plots.waterfall(positive_shap[0], show=False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_waterfall_case0.png", dpi=200, bbox_inches="tight")
    plt.close()

    lime_explainer = LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=list(X_train.columns),
        class_names=["no_disease", "disease"],
        mode="classification",
        discretize_continuous=True,
    )

    def lime_predict_proba(values):
        frame = pd.DataFrame(values, columns=X_train.columns)
        return rf.predict_proba(frame)

    lime_exp = lime_explainer.explain_instance(
        X_test.iloc[0].values,
        lime_predict_proba,
        num_features=5,
    )
    lime_exp.save_to_file(str(OUT_DIR / "lime_case0.html"))

    reference_idx = 0
    reference_row = X_test.iloc[[reference_idx]].copy()
    reference_pred = int(rf.predict(reference_row)[0])
    desired_class = 1 - reference_pred

    opposite_rows = X_test.copy()
    opposite_rows["pred"] = preds
    opposite_rows = opposite_rows[opposite_rows["pred"] == desired_class].drop(columns=["pred"])

    if opposite_rows.empty:
        print("no opposite class prediction found in test set, so no simple counterfactual was saved")
        return

    numeric_columns = list(X.columns)
    cf_row, changes = make_simple_counterfactual(rf, reference_row, opposite_rows, numeric_columns)

    counterfactual_table = pd.DataFrame(
        {
            "feature": list(X.columns),
            "original": [reference_row.iloc[0][col] for col in X.columns],
            "counterfactual": [cf_row[col] for col in X.columns],
        }
    )
    counterfactual_table["changed"] = (
        counterfactual_table["original"] != counterfactual_table["counterfactual"]
    )
    counterfactual_table.to_csv(OUT_DIR / "counterfactual_case0.csv", index=False)

    print("\nreference prediction:", reference_pred)
    print("wanted prediction:", desired_class)
    print("\nsmall changed features for simple counterfactual:")
    for column, old_value, new_value in changes:
        print(f"- {column}: {old_value} -> {new_value}")

    print("\nfiles saved in:", OUT_DIR)


if __name__ == "__main__":
    main()
