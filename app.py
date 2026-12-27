"""CareerAssist ML web application."""
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, flash, session, abort
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.exc import IntegrityError
from werkzeug.security import generate_password_hash, check_password_hash
from predictor import Predictor
from schema import FIELDS, BINARY

db=SQLAlchemy()
login_manager=LoginManager()
login_manager.login_view="login"
ROOT=Path(__file__).resolve().parent

class User(UserMixin,db.Model):
    id=db.Column(db.Integer,primary_key=True)
    name=db.Column(db.String(100),nullable=False)
    email=db.Column(db.String(254),unique=True,nullable=False)
    password=db.Column(db.String(255),nullable=False)

class Assessment(db.Model):
    id=db.Column(db.Integer,primary_key=True)
    user_id=db.Column(db.Integer,db.ForeignKey("user.id"),nullable=False,index=True)
    created_at=db.Column(db.DateTime,nullable=False,default=lambda:datetime.now(timezone.utc))
    profile=db.Column(db.JSON,nullable=False)
    probability=db.Column(db.Float,nullable=False)
    salary=db.Column(db.Integer,nullable=True)
    model_version=db.Column(db.String(100),nullable=False)

@login_manager.user_loader
def load_user(user_id):
    try:return db.session.get(User,int(user_id))
    except (ValueError,TypeError):return None

def latest():
    return Assessment.query.filter_by(user_id=current_user.id).order_by(Assessment.id.desc()).first()

def create_app(config=None):
    app=Flask(__name__)
    (ROOT/"instance").mkdir(exist_ok=True)
    app.config.update(SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        SQLALCHEMY_DATABASE_URI=os.environ.get("DATABASE_URL") or "sqlite:///"+str(ROOT/"instance/careerassist.db"),
        SQLALCHEMY_TRACK_MODIFICATIONS=False, SESSION_COOKIE_HTTPONLY=True,SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("HTTPS_ONLY")=="1",MAX_CONTENT_LENGTH=32768)
    if config:app.config.update(config)
    db.init_app(app)
    login_manager.init_app(app)
    predictor=Predictor()
    app.extensions["career_predictor"]=predictor

    def csrf_token():
        if "csrf" not in session:session["csrf"]=secrets.token_urlsafe(32)
        return session["csrf"]
    app.jinja_env.globals.update(csrf_token=csrf_token,FIELDS=FIELDS,BINARY=BINARY)
    @app.before_request
    def check_csrf():
        if request.method=="POST":
            token=request.form.get("csrf","")
            if not session.get("csrf") or not secrets.compare_digest(session["csrf"],token):
                abort(400,"Invalid or expired form token. Refresh the page.")
    @app.template_filter("pct")
    def pct(v):return f"{100*v:.1f}%"
    @app.template_filter("money")
    def money(v):return f"₹{v/100000:.2f} LPA" if v is not None else "Unavailable"

    @app.get("/")
    def index():
        return redirect(url_for("dashboard")) if current_user.is_authenticated else render_template("index.html",report=predictor.report)

    @app.route("/signup",methods=["GET","POST"])
    def signup():
        if current_user.is_authenticated:return redirect(url_for("dashboard"))
        if request.method=="POST":
            name=request.form.get("name","").strip()
            email=request.form.get("email","").strip().lower()
            password=request.form.get("password","")
            if not 1<=len(name)<=100 or not 3<=len(email)<=254 or "@" not in email or not 8<=len(password)<=128:
                flash("Enter a valid name, email and password of 8–128 characters.","error")
            else:
                try:
                    user=User(name=name,email=email,password=generate_password_hash(password))
                    db.session.add(user);db.session.commit()
                    flash("Account created. Sign in to continue.","success")
                    return redirect(url_for("login"))
                except IntegrityError:
                    db.session.rollback();flash("An account already exists for that email.","error")
        return render_template("auth.html",signup=True)

    @app.route("/login",methods=["GET","POST"])
    def login():
        if current_user.is_authenticated:return redirect(url_for("dashboard"))
        if request.method=="POST":
            email=request.form.get("email","").strip().lower()
            password=request.form.get("password","")
            user=User.query.filter_by(email=email).first()
            if user and check_password_hash(user.password,password):
                session.clear();login_user(user)
                return redirect(url_for("dashboard"))
            flash("Email or password is incorrect.","error")
        return render_template("auth.html",signup=False)

    @app.post("/logout")
    @login_required
    def logout():
        logout_user();session.clear()
        return redirect(url_for("index"))

    @app.get("/dashboard")
    @login_required
    def dashboard():
        record=latest()
        result=predictor.predict(record.profile) if record else None
        stale=record and record.model_version!=predictor.report["model_version"]
        return render_template("dashboard.html",result=result,record=record,stale=stale,report=predictor.report)

    @app.route("/predict",methods=["GET","POST"])
    @login_required
    def predict():
        record=latest();profile=record.profile if record else {k:v[4] for k,v in FIELDS.items()}
        if request.method=="POST":
            profile=request.form
            try:
                result=predictor.predict(profile)
            except ValueError as exc:
                flash(str(exc),"error")
                return render_template("profile.html",profile=profile,scenario=False),400
            db.session.add(Assessment(user_id=current_user.id,profile=result["profile"],probability=result["probability"],
                       salary=result["salary"],model_version=result["model_version"]))
            db.session.commit();flash("Assessment saved.","success")
            return redirect(url_for("dashboard"))
        return render_template("profile.html",profile=profile,scenario=False)

    @app.route("/scenario",methods=["GET","POST"])
    @login_required
    def scenario():
        record=latest()
        if not record:
            flash("Save an assessment before comparing scenarios.","error")
            return redirect(url_for("predict"))
        baseline=predictor.predict(record.profile,explain=False)
        result=None;profile=record.profile
        if request.method=="POST":
            profile=request.form
            try:result=predictor.predict(profile,explain=False)
            except ValueError as exc:
                flash(str(exc),"error")
                return render_template("profile.html",profile=profile,scenario=True,baseline=baseline,result=None),400
        return render_template("profile.html",profile=profile,scenario=True,baseline=baseline,result=result)

    @app.get("/history")
    @login_required
    def history():
        records=Assessment.query.filter_by(user_id=current_user.id).order_by(Assessment.id.desc()).limit(100).all()
        return render_template("history.html",records=records,report=predictor.report)

    @app.get("/graphs")
    @login_required
    def graphs():
        return render_template("evaluation.html",report=predictor.report)

    with app.app_context():db.create_all()
    return app

if __name__=="__main__":
    create_app().run(port=5002,debug=False)
