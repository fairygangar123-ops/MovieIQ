import ast
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

NUM = ["budget", "popularity", "runtime", "vote_average"]

def load_data(path="movies.csv"):
    df = pd.read_csv(path)
    df = df[(df.budget > 0) & (df.revenue > 0)].dropna().copy()
    df["genre_list"] = df.genres.apply(lambda s: [g["name"] for g in ast.literal_eval(s)] or ["Unknown"])
    df["success"] = (df.revenue > df.budget).astype(int)
    return df

def run_tests(df):
    t = {c: stats.ttest_ind(df[df.success == 1][c], df[df.success == 0][c], equal_var=False).pvalue for c in NUM}
    g = df.explode("genre_list")
    chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(g.genre_list, g.success))
    return t, chi2, p, dof

def design(df):
    genres = df.genre_list.str.join("|").str.get_dummies()
    return pd.concat([df[NUM], genres], axis=1)

def train(df):
    X, y = design(df), df.success
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, class_weight="balanced", random_state=42).fit(Xtr, ytr)
    pred = model.predict(Xte)
    scores = {"accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
              "recall": recall_score(yte, pred), "baseline": max(yte.mean(), 1 - yte.mean())}
    return model, X.columns, scores, confusion_matrix(yte, pred)
