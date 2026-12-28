"""Train, compare and explain customer churn classifiers."""
from pathlib import Path
import argparse,json,sqlite3,urllib.request
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,train_test_split,cross_validate
from sklearn.metrics import roc_auc_score,f1_score,precision_score,recall_score,confusion_matrix,classification_report
from xgboost import XGBClassifier
import shap

URL="https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
NUM=["tenure","MonthlyCharges","TotalCharges"]
CAT=["Partner","Dependents","PhoneService","MultipleLines","InternetService","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies","Contract","PaperlessBilling","PaymentMethod"]
FEATURES=NUM+CAT

def load_data(path):
    path=Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        urllib.request.urlretrieve(URL,path)
    raw=pd.read_csv(path)
    expected=["customerID","Churn"]+FEATURES
    if missing:=set(expected)-set(raw.columns):raise ValueError(f"Missing fields: {missing}")
    # The project intentionally omits gender and age-related SeniorCitizen.
    raw=raw[expected].drop_duplicates(subset="customerID")
    raw["TotalCharges"]=pd.to_numeric(raw["TotalCharges"],errors="coerce")
    with sqlite3.connect(":memory:") as conn:
        raw[["customerID","Churn"]+NUM].to_sql("billing",conn,index=False)
        raw[["customerID"]+CAT].to_sql("services",conn,index=False)
        df=pd.read_sql_query("SELECT b.*, "+", ".join("s."+c for c in CAT)+" FROM billing b JOIN services s USING(customerID) WHERE b.Churn IN ('Yes','No')",conn)
    return df

def preprocessor():
    return ColumnTransformer([
        ("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUM),
        ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),CAT)
    ],verbose_feature_names_out=False)

def pipeline(model):
    return Pipeline([("prep",preprocessor()),("model",model)])

def metrics(model,x,y,threshold=.5):
    probs=model.predict_proba(x)[:,1];pred=(probs>=threshold).astype(int)
    return {"roc_auc":round(float(roc_auc_score(y,probs)),4),"f1":round(float(f1_score(y,pred)),4),
            "precision":round(float(precision_score(y,pred,zero_division=0)),4),"recall":round(float(recall_score(y,pred)),4),
            "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()}

def explain(pipe,frame):
    prep=pipe.named_steps["prep"]; x=prep.transform(frame)
    explainer=shap.TreeExplainer(pipe.named_steps["model"])
    sv=np.asarray(explainer.shap_values(x))
    return sv,prep.get_feature_names_out()

def train(data_path,out_dir):
    df=load_data(data_path)
    x=df[FEATURES];y=df.Churn.map({"Yes":1,"No":0}).astype(int)
    train_x,test_x,train_y,test_y=train_test_split(x,y,test_size=.20,stratify=y,random_state=42)
    fit_x,val_x,fit_y,val_y=train_test_split(train_x,train_y,test_size=.20,stratify=train_y,random_state=42)
    ratio=(fit_y==0).sum()/(fit_y==1).sum()
    scoring={"auc":"roc_auc","f1":"f1"};cv=StratifiedKFold(3,shuffle=True,random_state=42)
    models={
      "logistic":pipeline(LogisticRegression(class_weight="balanced",max_iter=1500,random_state=42)),
      "xgboost":pipeline(XGBClassifier(n_estimators=180,max_depth=3,learning_rate=.055,subsample=.85,colsample_bytree=.85,scale_pos_weight=ratio,eval_metric="logloss",random_state=42,n_jobs=2))}
    results={}
    for name,p in models.items():
        scores=cross_validate(p,fit_x,fit_y,scoring=scoring,cv=cv,n_jobs=1)
        p.fit(fit_x,fit_y)
        probs=p.predict_proba(val_x)[:,1]
        threshold=max(np.linspace(.15,.85,71),key=lambda t:f1_score(val_y,probs>=t))
        results[name]={"cv_roc_auc":round(float(scores["test_auc"].mean()),4),"cv_f1_at_0_5":round(float(scores["test_f1"].mean()),4),
            "validation_threshold":round(float(threshold),2),"holdout":metrics(p,test_x,test_y,float(threshold))}
    # XGBoost is retained for tree-SHAP; logistic is an interpretable comparison.
    p=models["xgboost"];threshold=results["xgboost"]["validation_threshold"]
    sv,names=explain(p,test_x.iloc[:min(300,len(test_x))])
    importance=sorted(zip(names,np.abs(sv).mean(axis=0)),key=lambda v:float(v[1]),reverse=True)
    summary={"dataset":"IBM Telco Customer Churn example dataset","rows":len(df),"churn_rate":round(float(y.mean()),4),
             "split":{"fit":len(fit_x),"validation":len(val_x),"test":len(test_x)},"models":results,
             "global_shap":[{"feature":str(k),"mean_abs_shap":round(float(v),5)} for k,v in importance[:15]],
             "deployed_model":"xgboost"}
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(summary,indent=2))
    bundle={"pipeline":p,"threshold":threshold,"categories":{c:sorted(map(str,df[c].dropna().unique())) for c in CAT},
            "defaults":{**{c:float(df[c].median()) for c in NUM},**{c:str(df[c].mode().iloc[0]) for c in CAT}}}
    joblib.dump(bundle,out/"churn.joblib")
    print(json.dumps(summary,indent=2));return summary

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--data",default="data/telco.csv");parser.add_argument("--out",default="artifacts")
    args=parser.parse_args();train(args.data,args.out)
