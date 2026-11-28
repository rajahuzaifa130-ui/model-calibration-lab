#  MODEL CALIBRATION LAB  -  AUTOMATIC VERSION
DATA_FOLDER = None     
OVERRIDES = {}         
MODELS = ["Naive Bayes", "Random Forest"]   
OUTPUT_FOLDER = "calibration_output"
RANDOM_SEED = 42
MAX_ROWS = 20000     
# ---------------------------------------------------------------------
import glob
import os
import re
import shutil
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
IN_NOTEBOOK = "ipykernel" in sys.modules
try:
    import google.colab  
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
if not IN_NOTEBOOK:
    matplotlib.use("Agg")          
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
SHOW_PLOTS = IN_NOTEBOOK
DATA_EXTS = (".csv", ".tsv", ".xlsx", ".xls")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
class SkipDataset(Exception):
    """Raised when a dataset cannot be used. The message tells the reason."""
#  1. GETTING THE FILES (upload / window / folder / command line)
def collect_files():
    if DATA_FOLDER:
        return sorted(f for f in glob.glob(os.path.join(DATA_FOLDER, "*")) if f.lower().endswith(DATA_EXTS))
    if not IN_NOTEBOOK and len(sys.argv) > 1:
        found = []
        for a in sys.argv[1:]:
            if os.path.isdir(a):
                found += sorted(f for f in glob.glob(os.path.join(a, "*")) if f.lower().endswith(DATA_EXTS))
            else:
                found.append(a)
        return found
    if IN_COLAB:
        from google.colab import files
        print("Click 'Choose Files'  and uppload  CSV file(s) select karo one or many...")
        uploaded = files.upload()
        return [n for n in uploaded.keys() if n.lower().endswith(DATA_EXTS)]
    try:  # local PC: open a file selection window
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askopenfilenames(title="Select one or more CSV files",
                                             filetypes=[("Data files", "*.csv *.tsv *.xlsx *.xls")])
        root.destroy()
        if chosen:
            return list(chosen)
    except Exception:
        pass
    # last fallback: every data file in the current folder
    return sorted(f for f in glob.glob("*") if f.lower().endswith(DATA_EXTS))
#  2. READING + CLEANING
NA_VALUES = ["?", "NA", "N/A", "na", "n/a", "null", "NULL", "None", "", "nan", "NaN"]
def is_string_col(s):
    return s.dtype == object or pd.api.types.is_string_dtype(s)
def read_table(path):
    low = path.lower()
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, na_values=NA_VALUES)
    last_err = None
    for enc in ("utf-8-sig", "latin-1"):
        for kwargs in ({"sep": None, "engine": "python"}, {}):   
            try:
                return pd.read_csv(path, encoding=enc, na_values=NA_VALUES, **kwargs)
            except UnicodeDecodeError as e:
                last_err = e
                break
            except Exception as e:
                last_err = e
    raise SkipDataset(f"file could not be read ({last_err})")
def tidy(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        if is_string_col(df[c]):
            s = df[c]
            df[c] = s.where(s.isna(), s.astype(str).str.strip()).replace("", np.nan)
    return df
def is_id_like(name, s):
    name = str(name)
    low = name.lower().strip()
    if re.match(r"^(id|index|unnamed.*|row_?id|row_?number|serial.*|s\.?\s?no|sr\.?\s?no)$", low):
        return True
    if re.search(r"[_\s]id$", low) or re.search(r"[a-z]I[dD]$", name):
        return True
    if pd.api.types.is_integer_dtype(s) and s.nunique() == len(s) and len(s) > 20:
        return True
    return False
def clean_features(X):
    """Remove useless columns, convert text-numbers to numbers, bool to int."""
    X = X.copy()
    dropped = []
    for col in list(X.columns):
        s = X[col]
        if s.isna().all() or s.nunique(dropna=True) <= 1 or is_id_like(col, s):
            dropped.append(col); X = X.drop(columns=[col]); continue
        if s.dtype == bool:
            X[col] = s.astype(int)
        elif is_string_col(s):
            num = pd.to_numeric(s, errors="coerce")
            if num.notna().sum() >= 0.9 * s.notna().sum():
                X[col] = num                                  
            elif s.nunique() > 30:
                dropped.append(col); X = X.drop(columns=[col])  
    return X, dropped
#  3. AUTOMATIC TARGET DETECTION + 0/1 CONVERSION
STRONG_NAMES = {"target", "label", "class", "outcome", "y", "diagnosis", "status", "result", "response",
                "output", "survived", "churn", "default", "fraud", "disease", "decision", "approved", "income"}
KEYWORDS = ["target", "label", "outcome", "diagnosis", "churn", "fraud", "survived", "default", "disease", "class"]
POSITIVE_WORDS = {"1", "1.0", "yes", "y", "true", "t", "positive", "pos", "malignant", "m", "disease",
                  "bad", "churn", "fraud", "default", "abnormal", "present", "presence", ">50k", ">50k."}
def norm_name(c):
    return re.sub(r"[^a-z0-9]", "", str(c).lower())
def detect_target(df, override=None):
    cols = list(df.columns)
    if override:
        if override not in cols:
            raise SkipDataset(f"OVERRIDES column '{override}' not found. Columns: {cols}")
        return override, "chosen by you (OVERRIDES)"
    cands = []
    for i, c in enumerate(cols):
        s = df[c]
        if is_id_like(c, s) or s.nunique(dropna=True) != 2:
            continue
        n, score = norm_name(c), 0
        if n in STRONG_NAMES:
            score += 10
        elif any(k in n for k in KEYWORDS):
            score += 5
        if i == len(cols) - 1:
            score += 3
        cands.append((score, i, c))
    cands.sort(reverse=True)
    best = cands[0] if cands else None
    if best and best[0] >= 10:
        return best[2], "column name looks like a target"
    multi = [c for c in cols if norm_name(c) in STRONG_NAMES and 2 < df[c].nunique(dropna=True) <= 20]
    if multi:
        raise SkipDataset(f"target '{multi[0]}' has {df[multi[0]].nunique()} classes (multi-class). "
                          "This lab needs exactly 2 classes.")
    last = cols[-1]
    nu = df[last].nunique(dropna=True)
    if (not best or best[0] < 5) and 2 < nu <= 20 and (is_string_col(df[last]) or pd.api.types.is_integer_dtype(df[last])):
        raise SkipDataset(f"last column '{last}' has {nu} classes (multi-class). This lab needs exactly 2 classes.")
    if best and best[0] >= 3:
        return best[2], "last column / keyword in name"
    raise SkipDataset("no clear 2-class target column found. If you know it, add it in OVERRIDES, "
                      f"e.g. OVERRIDES = {{'file.csv': 'column_name'}}. 2-class columns seen: "
                      f"{[c for _, _, c in cands][:8]}")
def choose_positive(s):
    """Decide which of the two values becomes class 1."""
    if s.dtype == bool:
        return True, "True value"
    vals = sorted(s.dropna().unique(), key=str)
    num = pd.to_numeric(pd.Series(vals), errors="coerce")
    if num.notna().all():
        return vals[int(np.argmax(num.values))], "larger value"
    hits = [v for v in vals if str(v).strip().lower() in POSITIVE_WORDS]
    if len(hits) == 1:
        return hits[0], "known 'positive' word"
    return s.value_counts().idxmin(), "rarer class"
#  4. METRICS + CALIBRATION
def expected_calibration_error(y_true, y_prob, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(y_prob, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.sum():
            ece += (m.sum() / len(y_true)) * abs(y_true[m].mean() - y_prob[m].mean())
    return ece
def evaluate(y_true, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"Brier": brier_score_loss(y_true, p), "LogLoss": log_loss(y_true, p),
            "ECE": expected_calibration_error(y_true, p), "AUC": roc_auc_score(y_true, p),
            "Accuracy": accuracy_score(y_true, (p >= 0.5).astype(int))}
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))
def pct(before, after):
    return 100 * (before - after) / before if before > 0 else float("nan")
def make_model(name):
    if name == "Naive Bayes":
        return GaussianNB(), False
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1), False
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=3000), True
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(random_state=RANDOM_SEED), False
    raise ValueError(f"Unknown model '{name}'")
def make_preprocessor(X, scale):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    parts = [("num", Pipeline(num_steps), num_cols)]
    if cat_cols:
        parts.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                      cat_cols))
    return ColumnTransformer(parts)
#  5. THE EXPERIMENT FOR ONE FILE
def run_one(path):
    name = os.path.basename(path)
    tag = re.sub(r"[^A-Za-z0-9_-]", "_", os.path.splitext(name)[0])
    print("\n" + "=" * 80)
    print(f"DATASET: {name}")
    print("=" * 80)
    df = tidy(read_table(path))
    print(f"Rows = {len(df)}, Columns = {df.shape[1]}")
    target, why = detect_target(df, OVERRIDES.get(name))
    print(f"Target column detected : '{target}'   ({why})")
    df = df.dropna(subset=[target])
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=RANDOM_SEED)
        print(f"Large dataset: randomly reduced to {MAX_ROWS} rows for speed.")
    pos, pos_why = choose_positive(df[target])
    neg = [v for v in df[target].unique() if v != pos][0]
    y = (df[target] == pos).astype(int).to_numpy()
    print(f"Class 1 (positive)     : '{pos}'  ({pos_why})   |   Class 0: '{neg}'")
    print(f"Class counts (0 / 1)   : {np.bincount(y)}")
    if len(df) < 100:
        raise SkipDataset(f"too small ({len(df)} rows). At least 100 rows are needed.")
    if np.bincount(y).min() < 25:
        raise SkipDataset("one class has fewer than 25 examples, so it cannot be split and evaluated reliably.")
    X, dropped = clean_features(df.drop(columns=[target]))
    if dropped:
        print(f"Dropped useless columns: {dropped}")
    if X.shape[1] == 0:
        raise SkipDataset("no usable feature columns left.")
    def split(Xa, ya, size):
        return train_test_split(Xa, ya, test_size=size, stratify=ya, random_state=RANDOM_SEED)
    X_train, X_tmp, y_train, y_tmp = split(X, y, 0.4)
    X_cal, X_test, y_cal, y_test = split(X_tmp, y_tmp, 0.5)
    print(f"Split (60/20/20)       : train={len(X_train)}, calibration={len(X_cal)}, test={len(X_test)}")
    if len(X_cal) < 100:
        print("WARNING: calibration set is small, Isotonic regression may overfit.")
    results, probs_by_model = {}, {}
    for mname in MODELS:
        clf, scale = make_model(mname)
        pipe = Pipeline([("prep", make_preprocessor(X_train, scale)), ("clf", clf)])
        pipe.fit(X_train, y_train)                                   
        raw_cal = pipe.predict_proba(X_cal)[:, 1]                    
        platt = LogisticRegression(C=1e6, solver="lbfgs").fit(logit(raw_cal).reshape(-1, 1), y_cal)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw_cal, y_cal)
        raw = pipe.predict_proba(X_test)[:, 1]                       
        probs = {"Uncalibrated": raw,
                 "Platt scaling": platt.predict_proba(logit(raw).reshape(-1, 1))[:, 1],
                 "Isotonic": iso.predict(raw)}
        probs_by_model[mname] = probs
        for method, p in probs.items():
            results[(mname, method)] = evaluate(y_test, p)
    res = pd.DataFrame(results).T
    res.index.names = ["Model", "Method"]
    print("\nTABLE: metrics on TEST set (lower Brier / LogLoss / ECE = better)")
    print(res.round(4).to_string())
    res.round(4).to_csv(os.path.join(OUTPUT_FOLDER, f"{tag}_results.csv"))

    imp_rows, overall = [], []
    print("\n" + "-" * 80)
    print("SUMMARY (percentages)")
    print("-" * 80)
    print("Calibration does not change accuracy much; it fixes how trustworthy the probabilities are.")
    for mname in MODELS:
        b = res.loc[(mname, "Uncalibrated")]
        print(f"\n>> {mname}")
        print(f"   Accuracy                        : {b.Accuracy * 100:.1f}%")
        print(f"   Calibration score BEFORE (1-ECE): {(1 - b.ECE) * 100:.1f}%   (ECE = {b.ECE:.4f})")
        for method in ["Platt scaling", "Isotonic"]:
            c = res.loc[(mname, method)]
            print(f"   {method:<14}: calibration score {(1 - c.ECE) * 100:.1f}% | ECE improved {pct(b.ECE, c.ECE):+.1f}% "
                  f"| Brier {pct(b.Brier, c.Brier):+.1f}% | LogLoss {pct(b.LogLoss, c.LogLoss):+.1f}% "
                  f"| Accuracy {c.Accuracy * 100:.1f}%")
            imp_rows.append({"Model": mname, "Method": method, "ECE improvement %": pct(b.ECE, c.ECE),
                             "Brier improvement %": pct(b.Brier, c.Brier),
                             "LogLoss improvement %": pct(b.LogLoss, c.LogLoss)})
        ece = res.loc[mname]["ECE"]
        best = ece.idxmin()
        if best == "Uncalibrated":
            verdict = "no improvement (already well calibrated or data too small)"
            print(f"   RESULT: calibration did NOT improve ECE here (already well calibrated or data too small).")
        else:
            verdict = f"{best}"
            print(f"   RESULT: best = {best}, ECE {ece['Uncalibrated']:.4f} -> {ece[best]:.4f} "
                  f"({pct(ece['Uncalibrated'], ece[best]):.1f}% better).")
        overall.append({"Dataset": name, "Target": target, "Class 1": str(pos), "Rows": len(df), "Model": mname,
                        "Accuracy %": round(b.Accuracy * 100, 1), "ECE before": round(b.ECE, 4),
                        "ECE Platt": round(res.loc[(mname, 'Platt scaling')].ECE, 4),
                        "ECE Isotonic": round(res.loc[(mname, 'Isotonic')].ECE, 4),
                        "Best method": best,
                        "Best ECE improvement %": round(pct(ece['Uncalibrated'], ece[best]), 1)})
    pd.DataFrame(imp_rows).round(2).to_csv(os.path.join(OUTPUT_FOLDER, f"{tag}_improvement.csv"), index=False)
    # ---------------- graphs ----------------
    styles = {"Uncalibrated": ("tab:red", "o"), "Platt scaling": ("tab:blue", "s"), "Isotonic": ("tab:green", "^")}
    n = len(MODELS)
    fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 5), squeeze=False)
    for ax, (mname, probs) in zip(axes[0], probs_by_model.items()):
        ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
        for method, p in probs.items():
            try:
                fp, mp = calibration_curve(y_test, p, n_bins=8, strategy="quantile")
            except ValueError:
                continue
            ax.plot(mp, fp, marker=styles[method][1], color=styles[method][0], label=method)
        ax.set(title=f"Reliability diagram: {mname}", xlabel="Mean predicted probability",
               ylabel="Fraction of positives")
        ax.legend(); ax.grid(alpha=0.3)
    fig.suptitle(name, fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, f"{tag}_reliability.png"), dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close()
    fig, axes = plt.subplots(n, 3, figsize=(14, 3.5 * n), squeeze=False)
    for r, (mname, probs) in enumerate(probs_by_model.items()):
        for c, (method, p) in enumerate(probs.items()):
            axes[r, c].hist(p, bins=10, range=(0, 1), color=styles[method][0], alpha=0.8)
            axes[r, c].set_title(f"{mname}\n{method}", fontsize=10)
            axes[r, c].set_xlabel("Predicted probability")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, f"{tag}_histograms.png"), dpi=150)
    plt.close()

    res[["Brier", "LogLoss", "ECE"]].unstack(level=0).plot(kind="bar", figsize=(12, 5), rot=0)
    plt.title(f"{name}: calibration metrics (lower is better)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, f"{tag}_metrics_bar.png"), dpi=150)
    plt.close()
    return overall
files_to_run = collect_files()
if not files_to_run:
    print("no file is selcted. again run and chose CSV file(s).")
else:
    print(f"\n{len(files_to_run)} file(s) mili: {[os.path.basename(f) for f in files_to_run]}")
    overall_rows, skipped = [], []
    for f in files_to_run:
        try:
            overall_rows += run_one(f)
        except SkipDataset as e:
            skipped.append((os.path.basename(f), str(e)))
            print(f"\n>>> SKIPPED '{os.path.basename(f)}': {e}")
        except Exception as e:  
            skipped.append((os.path.basename(f), f"unexpected error: {e}"))
            print(f"\n>>> SKIPPED '{os.path.basename(f)}': unexpected error: {e}")
    print("\n" + "=" * 80)
    print("FINAL TABLE: ALL DATASETS")
    print("=" * 80)
    if overall_rows:
        final = pd.DataFrame(overall_rows)
        print(final.to_string(index=False))
        final.to_csv(os.path.join(OUTPUT_FOLDER, "ALL_DATASETS_summary.csv"), index=False)
    if skipped:
        print("\nSkipped files:")
        for fname, reason in skipped:
            print(f"  - {fname}: {reason}")
    print(f"\nGraphs and CSV tables saved in folder: '{OUTPUT_FOLDER}'")

    if overall_rows:
        shutil.make_archive("calibration_results", "zip", OUTPUT_FOLDER)
        print("All results zipped: calibration_results.zip")
        if IN_COLAB:
            try:
                from google.colab import files as _cf
                _cf.download("calibration_results.zip")
            except Exception:
                pass