import numpy as np,pandas as pd,pytest
from train import FEATURES,NUM,CAT,load_data,preprocessor,pipeline,metrics
from sklearn.linear_model import LogisticRegression

def sample(n=40):
    data={c:np.arange(n)+1 for c in NUM}
    for c in CAT:data[c]=["a","b"]*(n//2)
    data.update(customerID=[str(i) for i in range(n)],Churn=["Yes","No"]*(n//2))
    return pd.DataFrame(data)

def test_sql_and_cleanup(tmp_path):
    df=sample();df["TotalCharges"]=df["TotalCharges"].astype(object);df.loc[0,"TotalCharges"]=" ";p=tmp_path/"data.csv";df.to_csv(p,index=False)
    loaded=load_data(p)
    assert len(loaded)==40 and loaded.TotalCharges.isna().sum()==1

def test_unknown_category_and_probability():
    x=sample()[FEATURES];y=np.arange(len(x))%2
    p=pipeline(LogisticRegression(max_iter=1000)).fit(x,y)
    unknown=x.iloc[:1].copy();unknown["Contract"]="unseen"
    probs=p.predict_proba(unknown)
    assert probs.shape==(1,2) and np.isclose(probs.sum(),1)

def test_metrics():
    x=sample()[FEATURES];y=np.arange(len(x))%2
    p=pipeline(LogisticRegression()).fit(x,y)
    assert 0<=metrics(p,x,y)["f1"]<=1
