import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from core import *

st.set_page_config(page_title="MovieIQ", layout="wide")
st.title("MovieIQ: Film Success Predictor")

data = st.cache_data(load_data)()
model, cols, scores, cm = st.cache_resource(train)(data)
genres = sorted(data.genre_list.explode().unique())

picked = st.sidebar.multiselect("Genre", genres, default=genres)
min_vote = st.sidebar.slider("Minimum vote average", 0.0, 10.0, 0.0, 0.5)
view = data[data.genre_list.apply(lambda g: bool(set(g) & set(picked))) & (data.vote_average >= min_vote)]

eda, tests, predict = st.tabs(["EDA", "Statistics & model", "Predict"])
with eda:
    if view.empty:
        st.warning("No movies match these filters.")
    else:
        a, b = st.columns(2)
        a.metric("Movies", len(view))
        b.metric("Success rate", f"{view.success.mean():.1%}")
        fig, ax = plt.subplots(2, 2, figsize=(12, 9))
        sns.scatterplot(data=view, x="budget", y="revenue", hue="success", s=12, ax=ax[0, 0])
        view.explode("genre_list").groupby("genre_list").success.mean().plot.barh(ax=ax[0, 1], title="Success rate")
        sns.boxplot(data=view, x="success", y="popularity", ax=ax[1, 0])
        sns.heatmap(view[NUM + ["revenue", "success"]].corr(), annot=True, fmt=".2f", ax=ax[1, 1])
        plt.tight_layout()
        st.pyplot(fig)
with tests:
    st.caption("Calculated on the full dataset.")
    t, chi2, p, dof = run_tests(data)
    st.write("T-test p-values (successful vs not)", pd.Series(t, name="p-value"))
    st.write(f"Chi-square (genre vs success): {chi2:.2f}, dof {dof}, p = {p:.3f}")
    st.write("Test-set scores", pd.Series(scores, name="score"))
    st.write("Confusion matrix (rows = actual, columns = predicted)", cm)
    st.bar_chart(pd.Series(model.feature_importances_, index=cols))
with predict:
    budget = st.number_input("Budget", 1_000_000, 300_000_000, 50_000_000, 1_000_000)
    popularity = st.slider("Popularity", 0.0, 100.0, 50.0)
    runtime = st.slider("Runtime (minutes)", 80, 180, 120)
    vote = st.slider("Vote average", 0.0, 10.0, 6.0)
    genre = st.selectbox("Movie genre", genres)
    if st.button("Predict"):
        row = pd.DataFrame(0, index=[0], columns=cols, dtype=float)
        row.loc[0, NUM] = [budget, popularity, runtime, vote]
        row[genre] = 1
        prob = model.predict_proba(row)[0, 1]
        (st.success if prob >= 0.5 else st.error)(
            f"{'Success' if prob >= 0.5 else 'Not success'} (model probability of success: {prob:.0%})")
