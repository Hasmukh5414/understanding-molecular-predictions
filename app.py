"""Understanding Molecular Predictions: the dashboard's entry point (streamlit run app.py).

Two pages (the app opens on the Task 2 page):
  views/model_errors.py   Task 1: our 7 models, where they predict well and where they fail
  views/explanations.py   Task 2: the shared model explained with GNNExplainer, and how faithful the explanations are
"""

import streamlit as st

st.set_page_config(page_title="Understanding Molecular Predictions", layout="wide")
page = st.navigation([
    st.Page("views/model_errors.py", title="Model errors (Task 1)", icon=":material/insights:",
            url_path="model-errors"),
    st.Page("views/explanations.py", title="Explanations (Task 2)", icon=":material/psychology:", default=True),
])
page.run()
