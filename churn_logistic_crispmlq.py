# =============================================================================
#  TELECOM CHURN PREDICTION  --  Logistic Regression, the CRISP-ML(Q) way
#  Companion for: Supervised_Learning_Algorithms_and_Metrics.html (logistic part)
# -----------------------------------------------------------------------------
#  HOW TO RUN (VS Code):
#    1. Open this folder in VS Code. Install the "Python" + "Jupyter" extensions.
#    2. Each block below starts with  # %%  --> click "Run Cell". Run them ONE BY
#       ONE, top to bottom, and read the printed output.
#    3. See README_SETUP.md for the MySQL + virtual-environment setup.
#
#  CRISP-ML(Q) phases:
#    1 Business & Data Understanding | 2 Data Preparation | 3 Model Building (+HPO)
#    4 Evaluation | 5 Deployment | 6 Monitoring & Maintenance
#
#  Classification vs regression: here we predict a CATEGORY (churn: yes/no).
#  So we score with a confusion matrix, precision/recall/F1 and ROC-AUC -- not MAE/RMSE.
# =============================================================================


# %% ---------------------------------------------------------------------------
# PHASE 0 : Imports & configuration  (run once)
# -----------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, classification_report)
import statsmodels.api as sm
import joblib

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

# ---- MySQL connection details (edit these to match YOUR MySQL) --------------
MYSQL_USER = "root"
MYSQL_PASSWORD = "your_password_here"   # <-- change me (special chars @ # : / are OK)
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_DB = "telecom"                    # create this database once (see README)
TABLE_NAME = "telecom_churn"

CSV_PATH = "telecom_churn.csv"          # the raw file we start from
TARGET = "churn"                        # 1 = churned, 0 = stayed
ID_COL = "customer_id"                  # identifier, not a predictor
CATEGORICAL = ["contract_type"]
NUMERIC = ["tenure_months", "monthly_charges", "support_calls",
           "num_services", "is_senior"]


# %% ---------------------------------------------------------------------------
# PHASE 1 : BUSINESS & DATA UNDERSTANDING
#   Goal: flag customers likely to CHURN so retention can act before they leave.
#   Step 1a - load the raw CSV and look at it.
# -----------------------------------------------------------------------------
raw = pd.read_csv(CSV_PATH)

print("Shape (rows, cols):", raw.shape)          # -> (1500, 8)
print("\nFirst 5 rows:")
print(raw.head())
print("\nColumn types & non-nulls:")
print(raw.info())
print("\nChurn balance (target):")
print(raw[TARGET].value_counts(normalize=True).round(3))
# WHAT YOU SEE: ~22% churn, ~78% stay -> the classes are IMBALANCED. Keep that in
# mind: plain accuracy can look high just by predicting "stay" for everyone.


# %% ---------------------------------------------------------------------------
# PHASE 1 : Quick visual understanding -- who churns?
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
raw[TARGET].value_counts().plot(kind="bar", ax=ax[0], color=["#0080a8", "#f38020"])
ax[0].set_title("Class balance (0=stay, 1=churn)")
ax[0].set_xticklabels(["stay", "churn"], rotation=0)
raw.groupby(TARGET)["tenure_months"].mean().plot(kind="bar", ax=ax[1],
                                                  color=["#0080a8", "#f38020"])
ax[1].set_title("Avg tenure by churn")
ax[1].set_xticklabels(["stay", "churn"], rotation=0)
plt.tight_layout(); plt.show()
# WHAT YOU SEE: churners have MUCH shorter tenure -> tenure is a strong signal.


# %% ---------------------------------------------------------------------------
# PHASE 1 : Push the raw data INTO MySQL, then work FROM MySQL.
#   quote_plus() safely encodes passwords with special characters (@ # : /).
#   If MySQL is unreachable we fall back to the CSV so the rest still runs.
# -----------------------------------------------------------------------------
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus

engine = create_engine(
    f"mysql+pymysql://{quote_plus(MYSQL_USER)}:{quote_plus(MYSQL_PASSWORD)}"
    f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
)

try:
    raw.to_sql(TABLE_NAME, engine, if_exists="replace", index=False)
    with engine.connect() as conn:
        n = conn.execute(text(f"SELECT COUNT(*) FROM {TABLE_NAME}")).scalar()
    MYSQL_OK = True
    print(f"MySQL table '{TABLE_NAME}' now has {n} rows.")   # -> 1500
    # TIP: in MySQL Workbench / CLI:  SELECT * FROM telecom.telecom_churn LIMIT 5;
except Exception as e:
    MYSQL_OK = False
    print("Could NOT reach MySQL -- will use the CSV instead so you can continue.")
    print("  Reason:", str(e).splitlines()[0])
    print("  Fix: (1) start the MySQL server, (2) run  CREATE DATABASE telecom;")
    print("       (3) set MYSQL_PASSWORD at the top to your real password.")


# %% ---------------------------------------------------------------------------
# PHASE 1 : Pull the data back FROM MySQL (or CSV fallback) -- drives everything.
# -----------------------------------------------------------------------------
if MYSQL_OK:
    df = pd.read_sql(f"SELECT * FROM {TABLE_NAME}", engine)
    print("Pulled from MySQL:", df.shape)
else:
    df = pd.read_csv(CSV_PATH)
    print("Loaded from CSV (MySQL not available):", df.shape)
print(df.head())


# %% ---------------------------------------------------------------------------
# PHASE 2 : DATA PREPARATION
#   Quality checks, then define X (inputs) and y (target). Drop the id column.
# -----------------------------------------------------------------------------
print("Missing values per column:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())

X = df[NUMERIC + CATEGORICAL].copy()      # features (customer_id excluded)
y = df[TARGET].astype(int).copy()         # churn 0/1
print("\nX columns:", list(X.columns))
print("y (target):", y.name)


# %% ---------------------------------------------------------------------------
# PHASE 2 : Preprocessing recipe -- scale numerics, one-hot encode the contract.
#   Wrapped in a ColumnTransformer so preprocessing + model travel as ONE object.
# -----------------------------------------------------------------------------
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
    ]
)
print(preprocess)


# %% ---------------------------------------------------------------------------
# PHASE 3 : MODEL BUILDING -- train/test split.
#   stratify=y keeps the same churn ratio in both splits (important when imbalanced).
# -----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print("Train:", X_train.shape, " Test:", X_test.shape)
print("Churn rate  train=%.3f  test=%.3f" % (y_train.mean(), y_test.mean()))


# %% ---------------------------------------------------------------------------
# PHASE 3 : The MODEL ESTIMATE OUTPUT (statsmodels Logit) + ODDS RATIOS.
#   Unscaled features so coefficients read naturally. This is the interpretable
#   heart of logistic regression.
# -----------------------------------------------------------------------------
X_sm = pd.get_dummies(X_train, columns=CATEGORICAL, drop_first=True).astype(float)
X_sm = sm.add_constant(X_sm)
logit = sm.Logit(y_train.astype(float), X_sm).fit(disp=0)
print(logit.summary())

print("\nODDS RATIOS  (exp of each coefficient):")
print(np.exp(logit.params).round(3))

# ---- HOW TO READ THE OUTPUT --------------------------------------------------
#   coef       : effect on the LOG-ODDS of churn. Negative = lowers churn odds.
#   P>|z|      : p-value. < 0.05 -> the feature genuinely matters (all ours do).
#   Odds ratio = exp(coef). This is the intuitive number:
#       support_calls ~ 1.36  -> each extra support call raises churn ODDS ~36%.
#       is_senior     ~ 1.52  -> seniors have ~1.5x the odds of churning.
#       tenure_months ~ 0.95  -> each extra month LOWERS churn odds ~5%.
#       contract_Two-year ~ 0.16 -> a 2-year contract cuts churn odds ~84% vs
#                                    month-to-month. (Retention lever!)
#   OR > 1 pushes churn UP, OR < 1 pulls it DOWN, OR = 1 means no effect.


# %% ---------------------------------------------------------------------------
# PHASE 3 : The same model in scikit-learn (the object we tune & deploy).
#   class_weight="balanced" tells it to pay more attention to the rarer churners.
# -----------------------------------------------------------------------------
logreg = Pipeline([("prep", preprocess),
                   ("model", LogisticRegression(max_iter=1000,
                                                class_weight="balanced"))])
logreg.fit(X_train, y_train)
print("Trained. Example predicted churn probabilities (first 5 test rows):")
print(np.round(logreg.predict_proba(X_test)[:5, 1], 3))
# predict_proba gives P(churn). predict() applies the default 0.5 threshold.


# %% ---------------------------------------------------------------------------
# PHASE 3 : HYPERPARAMETER OPTIMIZATION (HPO) -- Grid Search with cross-validation.
#   C = inverse regularization strength (small C = stronger penalty). We also try
#   L1 vs L2 penalties. Scored by ROC-AUC (threshold-free) via 5-fold CV.
# -----------------------------------------------------------------------------
grid_pipe = Pipeline([("prep", preprocess),
                      ("model", LogisticRegression(max_iter=2000,
                                                   solver="liblinear",
                                                   class_weight="balanced"))])
param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__penalty": ["l1", "l2"],
}
grid = GridSearchCV(grid_pipe, param_grid, cv=5, scoring="roc_auc")
grid.fit(X_train, y_train)
print("Best params:", grid.best_params_)
print("Best CV AUC:", round(grid.best_score_, 3))
best_model = grid.best_estimator_


# %% ---------------------------------------------------------------------------
# PHASE 3 : (Optional) smarter HPO with Optuna.   Run once:  pip install optuna
# -----------------------------------------------------------------------------
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        C = trial.suggest_float("C", 1e-3, 100, log=True)
        penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
        pipe = Pipeline([("prep", preprocess),
                         ("model", LogisticRegression(C=C, penalty=penalty,
                                                      solver="liblinear",
                                                      class_weight="balanced",
                                                      max_iter=2000))])
        return cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc").mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=40)
    print("Optuna best params:", study.best_params)
    print("Optuna best AUC:", round(study.best_value, 3))
except ImportError:
    print("optuna not installed -- run: pip install optuna  (this cell is optional)")


# %% ---------------------------------------------------------------------------
# PHASE 4 : EVALUATION -- confusion matrix + the classification metrics.
# -----------------------------------------------------------------------------
proba = best_model.predict_proba(X_test)[:, 1]   # P(churn)
pred = best_model.predict(X_test)                # 0/1 at threshold 0.5

cm = confusion_matrix(y_test, pred)
print("Confusion matrix  [[TN FP] [FN TP]]:\n", cm)
tn, fp, fn, tp = cm.ravel()
print(f"\nTP={tp}  FP={fp}  FN={fn}  TN={tn}")
print(f"Accuracy  = {accuracy_score(y_test, pred):.3f}   (TP+TN)/all")
print(f"Precision = {precision_score(y_test, pred):.3f}   TP/(TP+FP)  few false alarms")
print(f"Recall    = {recall_score(y_test, pred):.3f}   TP/(TP+FN)  few missed churners")
print(f"F1        = {f1_score(y_test, pred):.3f}   balance of the two")
print(f"ROC-AUC   = {roc_auc_score(y_test, proba):.3f}   ranking quality, 0.5=random")
print("\nFull report:\n", classification_report(y_test, pred, digits=3))

ConfusionMatrixDisplay(cm, display_labels=["stay", "churn"]).plot(cmap="Blues")
plt.title("Confusion matrix"); plt.show()


# %% ---------------------------------------------------------------------------
# PHASE 4 : The ROC curve (and AUC) -- the trade-off across every threshold.
# -----------------------------------------------------------------------------
fpr, tpr, thr = roc_curve(y_test, proba)
auc = roc_auc_score(y_test, proba)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, color="#0080a8", lw=2.5, label=f"Model (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "--", color="#9aa5ad", label="Random (AUC = 0.5)")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC curve"); plt.legend(); plt.tight_layout(); plt.show()


# %% ---------------------------------------------------------------------------
# PHASE 4 : THRESHOLD tuning -- lower the 0.5 cut-off to catch more churners.
#   Retention cares about RECALL (don't miss churners), so we may accept more
#   false alarms. See how metrics move as the threshold drops.
# -----------------------------------------------------------------------------
for t in [0.5, 0.4, 0.3, 0.25]:
    p_t = (proba >= t).astype(int)
    print(f"threshold={t:>4}:  recall={recall_score(y_test, p_t):.3f}  "
          f"precision={precision_score(y_test, p_t):.3f}  f1={f1_score(y_test, p_t):.3f}")
# WHAT YOU SEE: as the threshold falls, recall rises (catch more churners) while
# precision falls (more false alarms). Pick the threshold that fits the business.


# %% ---------------------------------------------------------------------------
# PHASE 5 : DEPLOYMENT -- refit on ALL data and save ONE artifact for production.
#   We also save the chosen decision threshold alongside the pipeline.
# -----------------------------------------------------------------------------
final_model = grid.best_estimator_
final_model.fit(X, y)
DECISION_THRESHOLD = 0.30                       # retention-friendly (higher recall)
joblib.dump({"pipeline": final_model, "threshold": DECISION_THRESHOLD},
            "churn_model.joblib")
print("Saved -> churn_model.joblib  (threshold =", DECISION_THRESHOLD, ")")

# Score one new customer (raw inputs -> churn probability -> flag):
new_customer = pd.DataFrame([{
    "tenure_months": 4, "monthly_charges": 95.0, "support_calls": 5,
    "num_services": 2, "is_senior": 1, "contract_type": "Month-to-month",
}])
p_churn = float(final_model.predict_proba(new_customer)[0, 1])
print(f"P(churn) = {p_churn:.2f}  ->  "
      f"{'AT RISK (act now)' if p_churn >= DECISION_THRESHOLD else 'likely to stay'}")


# %% ---------------------------------------------------------------------------
# PHASE 6 : MONITORING & MAINTENANCE
#   Watch for (a) input drift and (b) a rising churn rate over time.
# -----------------------------------------------------------------------------
def check_drift(reference: pd.DataFrame, live: pd.DataFrame, col="tenure_months"):
    ref_mean, live_mean = reference[col].mean(), live[col].mean()
    shift = abs(live_mean - ref_mean) / ref_mean * 100
    print(f"{col}: train mean={ref_mean:.1f}, live mean={live_mean:.1f}, shift={shift:.1f}%")
    if shift > 20:
        print("  ALERT: input distribution shifted -> consider retraining.")
    return shift

check_drift(df, df.sample(300, random_state=1))
# MAINTENANCE CHECKLIST: monthly re-pull from MySQL, re-check AUC/recall, retrain if
# they degrade or drift fires, and re-tune the threshold to the current churn cost.
