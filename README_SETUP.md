# Telecom Churn Prediction — Setup & Run Guide (VS Code + MySQL)

Companion to `Supervised_Learning_Algorithms_and_Metrics.html` (logistic-regression
part). Follow the CRISP-ML(Q) build end to end: load data → MySQL → model → HPO →
evaluate → deploy. This is the **classification** twin of the LinearRegression project.

## Files
| File | What it is |
|------|------------|
| `telecom_churn.csv` | Raw data — 1,500 anonymised customers (~22% churn) |
| `churn_logistic_crispmlq.py` | Main script, run **cell by cell** in VS Code |
| `app.py` | Streamlit web app for production serving (Phase 5) |
| `churn_model.joblib` | Saved model + threshold (created when you run Phase 5) |

## 1. VS Code setup + virtual environment
1. Install **VS Code**, then the **Python** and **Jupyter** extensions.
2. Open this folder: `File ▸ Open Folder…` → `LogisticRegression`.
3. Create an **isolated virtual environment** and install the packages. In the VS Code
   terminal, from inside the `LogisticRegression` folder:

   **macOS / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   **Windows (PowerShell)**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   When active you'll see `(.venv)` at the start of the terminal prompt.
4. Point VS Code at it: Command Palette (`Ctrl/Cmd+Shift+P`) → **Python: Select
   Interpreter** → choose the one under `.venv`.

> A `.venv` folder is already created here with everything installed. To start fresh,
> delete `.venv` and repeat step 3. Do **not** commit `.venv` to git (see `.gitignore`).

## 2. MySQL setup
1. Install / start **MySQL Server** (MySQL Workbench optional GUI).
2. Create the database once:
   ```sql
   CREATE DATABASE telecom;
   ```
   You do **not** need to create the table — `pandas.to_sql` builds it for you.
3. Edit the connection block at the top of `churn_logistic_crispmlq.py`:
   ```python
   MYSQL_USER = "root"
   MYSQL_PASSWORD = "your_password_here"   # special chars @ # : / are handled
   MYSQL_HOST = "localhost"
   MYSQL_PORT = 3306
   MYSQL_DB   = "telecom"
   ```

## 3. Run the model, one cell at a time
Each block starts with `# %%`. Click **Run Cell**, in order:

| Phase | Cells do… |
|-------|-----------|
| 0 | Imports & config |
| 1 | Load CSV → explore (class balance) → **push into MySQL** → **pull from MySQL** |
| 2 | Data prep: drop id, features/target, preprocessing recipe |
| 3 | Stratified train/test split → **Logit estimate table + odds ratios** → sklearn model → **HPO (GridSearch + Optuna)** |
| 4 | Evaluation: confusion matrix, precision/recall/F1, **ROC-AUC**, threshold tuning |
| 5 | **Deploy**: refit → save `churn_model.joblib` (pipeline + threshold) |
| 6 | Monitoring: drift check |

Verify the data landed in MySQL any time:
```sql
SELECT COUNT(*) FROM telecom.telecom_churn;   -- 1500
SELECT * FROM telecom.telecom_churn LIMIT 5;
```

> **MySQL troubleshooting**
> - Passwords with special characters (`@ # : /`) are handled automatically (URL-encoded).
> - `Can't connect to MySQL server` = server not running, `telecom` database missing, or
>   wrong password. Start MySQL, run `CREATE DATABASE telecom;`, set `MYSQL_PASSWORD`.
> - If MySQL is unreachable the script **prints a message and falls back to the CSV**, so
>   the rest of the phases still run. Fix MySQL and re-run the two Phase 1 cells.

## 4. Reading the model estimate output (Phase 3)
`logit.summary()` prints the logistic table; the intuitive numbers are the **odds ratios**
(`exp(coef)`):
- **coef** — effect on the log-odds of churn; negative lowers churn.
- **P>|z|** — p-value; `< 0.05` means the feature genuinely matters (all ours are ~0.000).
- **Odds ratio = exp(coef)** — `> 1` raises churn odds, `< 1` lowers them. Examples:
  - `support_calls ≈ 1.36` → each extra support call raises churn odds ~36%.
  - `is_senior ≈ 1.52` → seniors ~1.5× the odds of churning.
  - `contract Two-year ≈ 0.16` → a 2-year contract cuts churn odds ~84% vs month-to-month.
  - `tenure_months ≈ 0.95` → each extra month lowers churn odds ~5%.

Expected test scores: **ROC-AUC ≈ 0.81**. At the default 0.5 threshold recall is low
(churn is rare) — Phase 4 shows how lowering the threshold trades precision for recall.

## 5. Deploy (Phase 5)
After Phase 5 saves `churn_model.joblib`, launch the app:
```bash
streamlit run app.py
```
Enter a customer's details → get a churn probability and an AT-RISK / likely-to-stay flag
(using the saved decision threshold). In production you would host this and point it at
the live MySQL table so retention teams act on fresh scores.

## 6. Push the project to GitHub
`.venv` and `churn_model.joblib` are git-ignored, so only source files upload.
A git repo is already initialised here with a first commit.

**First-time push** — create an empty repo at <https://github.com/new> (e.g.
`logistic-regression-churn`), then:
```bash
git remote add origin https://github.com/<your-username>/logistic-regression-churn.git
git push -u origin main
```
Or with the GitHub CLI:
```bash
gh auth login
gh repo create logistic-regression-churn --private --source=. --remote=origin --push
```

**Push changes later** — the everyday loop:
```bash
git add .
git commit -m "Describe what you changed"
git push
```
Or use VS Code's **Source Control** panel to stage, commit and push with buttons.
