import re
from pathlib import Path
import pytest
from app import create_app,db,Assessment
from predictor import Predictor
from schema import FIELDS, FEATURES, parse_profile, load_data, TARGET

ROOT=Path(__file__).resolve().parents[1]
DEFAULT={k:v[4] for k,v in FIELDS.items()}

@pytest.fixture
def app():
    app=create_app({"TESTING":True,"SQLALCHEMY_DATABASE_URI":"sqlite:///:memory:","SECRET_KEY":"test-only"})
    yield app
    with app.app_context():db.drop_all()

def token(response):
    return re.search(rb'name="csrf" value="([^"]+)"',response.data).group(1).decode()

def signin(client,email="student@example.test"):
    r=client.get("/signup")
    assert r.status_code==200
    r=client.post("/signup",data={"csrf":token(r),"name":"Student","email":email,"password":"password123"},follow_redirects=True)
    assert r.status_code==200
    r=client.post("/login",data={"csrf":token(r),"email":email,"password":"password123"},follow_redirects=True)
    assert r.status_code==200
    return r

def test_predictions_schema_and_legacy_formula():
    service=Predictor()
    r=service.predict(DEFAULT)
    assert 0<=r["probability"]<=1
    assert len(r["local_effects"])==10
    assert r["salary"]>0
    p=service.salary
    expected=p["intercept"]+sum((DEFAULT[k]-m)/s*c for k,m,s,c in zip(FEATURES,p["mean"],p["scale"],p["coefficients"]))
    assert r["salary"]==round(expected)
    effect=r["local_effects"][0]
    assert effect["delta"]==pytest.approx(100*(r["probability"]-service.probability({**DEFAULT,effect["key"]:effect["reference"]})))

@pytest.mark.parametrize("values",[
    {**DEFAULT,"CGPA":11},
    {**DEFAULT,"CGPA":"nan"},
    {**DEFAULT,"Internships":1.5},
    {**DEFAULT,"PlacementTraining":2},
    {**DEFAULT,"SoftSkillsRating":0},
    {k:v for k,v in DEFAULT.items() if k!="CGPA"}
])
def test_invalid_profiles(values):
    with pytest.raises(ValueError):parse_profile(values)

def test_out_of_training_range_warning():
    r=Predictor().predict({**DEFAULT,"CGPA":9.53})
    assert any(w["label"]=="CGPA" for w in r["warnings"])
    assert not r["suggestions"]

def test_evaluation_report_and_dataset():
    service=Predictor()
    data,raw=load_data(ROOT/"data/placementdata.csv")
    assert raw==10000 and len(data)==9928
    report=service.report
    assert report["train_rows"]+report["test_rows"]==len(data)
    assert sum(map(sum,report["holdout"]["confusion"]))==report["test_rows"]
    assert report["holdout"]["roc_auc"]>0.5
    assert report["selected_model"]==max(report["comparison"],key=lambda x:x["cv_auc"])["name"]

def test_auth_and_scenario(app):
    c=app.test_client()
    assert c.get("/").status_code==200
    assert c.get("/dashboard").status_code==302
    assert c.post("/login",data={}).status_code==400
    signin(c)
    r=c.get("/predict")
    assert r.status_code==200
    csrf=token(r)
    r=c.post("/predict",data={**DEFAULT,"csrf":csrf},follow_redirects=True)
    assert r.status_code==200
    assert b"What influenced this estimate" in r.data
    assert c.get("/history").status_code==200
    r=c.get("/graphs")
    assert r.status_code==200
    assert b"Held-out confusion matrix" in r.data
    r=c.get("/scenario")
    assert r.status_code==200
    r=c.post("/scenario",data={**DEFAULT,"Internships":2,"csrf":token(r)},follow_redirects=True)
    assert r.status_code==200 and b"Modeled change" in r.data
    with app.app_context():assert Assessment.query.count()==1
    r=c.get("/predict")
    r=c.post("/predict",data={**DEFAULT,"CGPA":"-1","csrf":token(r)})
    assert r.status_code==400
    with app.app_context():assert Assessment.query.count()==1

def test_history_is_private(app):
    one=app.test_client();signin(one,"one@example.test")
    r=one.get("/predict")
    one.post("/predict",data={**DEFAULT,"csrf":token(r)})
    two=app.test_client();signin(two,"two@example.test")
    assert b"No saved assessments yet." in two.get("/history").data
    assert two.get("/scenario").status_code==302
    r=one.get("/history")
    assert b"No saved assessments yet." not in r.data
    assert one.get("/logout").status_code==405
    assert one.post("/logout",data={"csrf":token(r)}).status_code==302
    assert one.get("/dashboard").status_code==302
