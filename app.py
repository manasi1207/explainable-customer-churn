import json
from pathlib import Path
import joblib,pandas as pd,streamlit as st
from train import NUM,CAT,FEATURES,explain
st.set_page_config(page_title="Retain | Churn intelligence",layout="wide")
st.title("Retain")
st.caption("Customer retention insights · predictive model and explainability")
root=Path(__file__).resolve().parent/"artifacts"
if not (root/"churn.joblib").exists():
    st.info("Train the model first: python train.py")
    st.stop()
@st.cache_resource
def load():return joblib.load(root/"churn.joblib"),json.loads((root/"metrics.json").read_text())
bundle,report=load()
st.warning("Educational model. Scores are estimates, not calibrated probabilities or grounds for consequential automated decisions.")
tab1,tab2=st.tabs(["Risk explorer","Model evaluation"])
with tab1:
    with st.form("customer"):
        cols=st.columns(3);values={}
        for i,c in enumerate(NUM):
            values[c]=cols[i%3].number_input(c,min_value=0.0,value=bundle["defaults"][c],step=1.0)
        for i,c in enumerate(CAT):
            choices=bundle["categories"][c];values[c]=cols[i%3].selectbox(c,choices,index=choices.index(bundle["defaults"][c]))
        submit=st.form_submit_button("Estimate churn risk",type="primary")
    if submit:
        row=pd.DataFrame([values],columns=FEATURES)
        p=float(bundle["pipeline"].predict_proba(row)[0,1]);threshold=bundle["threshold"]
        sv,names=explain(bundle["pipeline"],row)
        st.metric("Estimated churn score",f"{p:.1%}", "Above decision threshold" if p>=threshold else "Below decision threshold",delta_color="off")
        st.caption(f"Validation-selected threshold: {threshold:.2f}")
        df=pd.DataFrame({"feature":names,"SHAP (log-odds)":sv[0]});df["magnitude"]=df.iloc[:,1].abs()
        df=df.nlargest(10,"magnitude").set_index("feature")
        st.bar_chart(df["SHAP (log-odds)"],horizontal=True)
        st.caption("Positive contributions increase model log-odds; negative contributions reduce them. SHAP is not causal.")
with tab2:
    st.subheader("Held-out test performance")
    rows=[{"model":k,"CV AUC":v["cv_roc_auc"],**{m:v["holdout"][m] for m in ("roc_auc","f1","precision","recall")}} for k,v in report["models"].items()]
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.subheader("Global SHAP importance")
    st.bar_chart(pd.DataFrame(report["global_shap"]).set_index("feature"),horizontal=True)
    st.caption(f"{report['rows']:,} customer rows; test set held apart before preprocessing and model tuning.")
