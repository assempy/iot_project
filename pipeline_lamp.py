"""Final project pipeline: simulated ESP32-S3 telemetry -> preprocessing -> ML.
Run: python pipeline.py   (seed fixed => reproducible)"""
import numpy as np, pandas as pd, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_auc_score)
SEED=42; rng=np.random.default_rng(SEED)
DT=5; DAYS=14; N=DAYS*86400//DT; THR=2000; HOLD=5; HORIZON=60//DT
plt.rcParams.update({"figure.dpi":130,"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})

# ---------- 1. SIMULATION (mimics midterm firmware logic) ----------
t=np.arange(N)*DT; ts=pd.Timestamp("2026-11-02")+pd.to_timedelta(t,unit="s")
hour=(t%86400)/3600
day_curve=np.clip(np.sin((hour-6)/12*np.pi),0,None)          # sunrise 6, sunset 18
cloud=np.repeat(rng.uniform(0.55,1.0,DAYS),86400//DT)        # daily cloudiness
base=300+3300*day_curve*cloud
light=base+rng.normal(0,60,N)   # sensor noise
light+=np.linspace(0,40,N)                                    # slow drift
# arrivals (visits) with hourly rate
rate=np.array([.2,.1,.1,.1,.2,.6,2,4,3,1.5,1,1,1.5,1,1,1,1.5,2.5,3.5,4,4,3,1.5,.5])  # visits/hour
motion=np.zeros(N,dtype=int)
for d in range(DAYS):
    wk=1.3 if d%7 in (5,6) else 1.0
    for h in range(24):
        for _ in range(rng.poisson(rate[h]*wk)):
            start=int((d*86400+h*3600+rng.uniform(0,3600))/DT)
            dur=int(rng.gamma(3,12)/DT)+2                    # presence ~ 36 s avg
            end=min(N,start+dur)
            # PIR retriggers: bursts of HIGH with gaps
            m=(rng.random(end-start)<0.8).astype(int); motion[start:end]|=m
motion_true=motion.copy()
# controller state machine (HOLD 5 s, thresholds as in midterm)
mode=np.empty(N,dtype=object); led=np.zeros(N); last=-10**9
for i in range(N):
    if motion[i]: last=i; mode[i]="MOTION"; led[i]=100
    elif (i-last)*DT<=HOLD: mode[i]="HOLD"; led[i]=100
    elif light[i]>THR: mode[i]="DAY"; led[i]=0
    else: mode[i]="NIGHT"; led[i]=30
raw=pd.DataFrame({"timestamp":ts,"light_adc":light.round(0),"motion":motion,"mode":mode,"led_pct":led})
# inject realistic faults: dropouts (NaN), spikes (outliers)
idx=rng.choice(N,int(.008*N),replace=False); raw.loc[idx,"light_adc"]=np.nan
idx=rng.choice(N,int(.002*N),replace=False); raw.loc[idx,"light_adc"]=rng.choice([0,4095],len(idx))
idx=rng.choice(N,int(.003*N),replace=False); raw.loc[idx,"motion"]=np.nan
raw.to_csv("lighting_telemetry_raw.csv",index=False)
stats={"rows_raw":len(raw),"na_light":int(raw.light_adc.isna().sum()),"na_motion":int(raw.motion.isna().sum()),
       "spikes":int(((raw.light_adc==0)|(raw.light_adc==4095)).sum())}

# ---------- 2. PREPROCESSING ----------
df=raw.copy()
df.loc[df.light_adc.isin([0,4095]) & (df.light_adc.diff().abs()>1500),"light_adc"]=np.nan  # spike filter
# rolling median (backward only) to remove isolated spikes
med=df.light_adc.rolling(5,min_periods=1).median()
df["light_adc"]=np.where(df.light_adc.isna()|(df.light_adc.sub(med).abs()>800),med,df.light_adc)
df["light_adc"]=df.light_adc.ffill().bfill()
df["motion"]=df.motion.ffill().fillna(0).astype(int)        # forward-fill only: no future info
stats["spikes_fixed"]=True
# feature engineering - every feature uses only past/present samples
df["hour_sin"]=np.sin(2*np.pi*(df.timestamp.dt.hour+df.timestamp.dt.minute/60)/24)
df["hour_cos"]=np.cos(2*np.pi*(df.timestamp.dt.hour+df.timestamp.dt.minute/60)/24)
df["is_weekend"]=(df.timestamp.dt.dayofweek>=5).astype(int)
m=df.motion
df["motion_1min"]=m.rolling(12,min_periods=1).sum()
df["motion_5min"]=m.rolling(60,min_periods=1).sum()
df["motion_30min"]=m.rolling(360,min_periods=1).sum()
grp=(m==1).cumsum(); df["since_motion"]=(df.groupby(grp).cumcount()*DT).clip(upper=3600)
df["light_delta"]=df.light_adc.diff(12).fillna(0)
df["light_roll"]=df.light_adc.rolling(12,min_periods=1).mean()
df["is_dark"]=(df.light_roll<THR).astype(int)
# target: motion in the NEXT 60 s (strictly future window t+1..t+12)
fut=m[::-1].rolling(HORIZON,min_periods=1).max()[::-1].shift(-1)
df["target"]=fut
df=df.iloc[:-HORIZON].copy(); df["target"]=df.target.astype(int)
FEATS=["light_adc","motion","hour_sin","hour_cos","motion_1min","motion_5min","since_motion","is_dark"]
df.to_csv("lighting_telemetry_clean.csv",index=False)

# ---------- 3. EDA ----------
fig,ax=plt.subplots(2,1,figsize=(9,5),sharex=True)
w=df[(df.timestamp>="2026-11-04")&(df.timestamp<"2026-11-05")]
ax[0].plot(w.timestamp,w.light_adc,color="#2a6fb0",lw=.8); ax[0].axhline(THR,color="#c0392b",ls="--",lw=1,label=f"threshold = {THR}")
ax[0].set_ylabel("LDR (ADC)"); ax[0].legend(frameon=False)
ax[1].fill_between(w.timestamp,w.motion,step="mid",color="#555"); ax[1].set_ylabel("PIR (0/1)"); ax[1].set_xlabel("Time, 4 Nov 2026")
fig.tight_layout(); fig.savefig("figs/signals_day.png"); plt.close()

hh=df.groupby(df.timestamp.dt.hour).agg(light=("light_adc","mean"),mot=("motion","mean"))
fig,ax=plt.subplots(figsize=(8,3.4)); ax.bar(hh.index,hh.mot*100,color="#555"); ax.set_xlabel("Hour of day"); ax.set_ylabel("PIR HIGH, % of samples")
ax2=ax.twinx(); ax2.plot(hh.index,hh.light,color="#2a6fb0"); ax2.set_ylabel("Mean LDR (ADC)",color="#2a6fb0"); ax2.spines["right"].set_visible(True)
fig.tight_layout(); fig.savefig("figs/hourly.png"); plt.close()

modes=df["mode"].value_counts(); 
fig,ax=plt.subplots(figsize=(6,3.2)); ax.bar(modes.index,modes.values/len(df)*100,color=["#2a6fb0","#555","#c0392b","#e0a030"][:len(modes)])
ax.set_ylabel("% of time"); fig.tight_layout(); fig.savefig("figs/modes.png"); plt.close()

corr=df[FEATS+["target"]].corr()
fig,ax=plt.subplots(figsize=(8,6.5)); sns.heatmap(corr,annot=True,fmt=".2f",cmap="RdBu_r",center=0,annot_kws={"size":7},ax=ax,cbar_kws={"shrink":.8})
fig.tight_layout(); fig.savefig("figs/heatmap.png"); plt.close()

# ---------- 4. SPLIT (chronological, no leakage) ----------
day=(df.timestamp-df.timestamp.iloc[0]).dt.days
tr,va,te=day<9,(day>=9)&(day<11),day>=11
# gap of 60 s at boundaries so target windows don't overlap
for msk in (tr,va): 
    last=np.where(msk)[0][-HORIZON:]; msk.iloc[last]=False
X,y=df[FEATS],df.target
split={k:int(v.sum()) for k,v in zip(["train","val","test"],[tr,va,te])}
split["pos_rate"]={k:round(float(y[v].mean()),4) for k,v in zip(["train","val","test"],[tr,va,te])}

# ---------- 5. MODELS ----------
models={"Logistic Regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced")),
        "Random Forest":RandomForestClassifier(n_estimators=150,max_depth=12,min_samples_leaf=20,class_weight="balanced",n_jobs=-1,random_state=SEED)}
res={}; fig,axs=plt.subplots(1,2,figsize=(8,3.6)); probs={}
def metr(yt,yp,pp): return dict(Accuracy=accuracy_score(yt,yp),Precision=precision_score(yt,yp,zero_division=0),
                      Recall=recall_score(yt,yp),F1=f1_score(yt,yp),AUC=roc_auc_score(yt,pp))
# baseline: persistence (predict motion_5min>0)
bp=(df.loc[te,"motion_5min"]>0).astype(int); res["Baseline (motion in last 5 min)"]=metr(y[te],bp,df.loc[te,"motion_5min"])
cms={}
for (n,mdl),a in zip(models.items(),axs):
    mdl.fit(X[tr],y[tr]); pv=mdl.predict_proba(X[va])[:,1]
    # choose threshold on VALIDATION only
    ths=np.linspace(.1,.9,33); th=ths[np.argmax([f1_score(y[va],pv>=t) for t in ths])]
    pp=mdl.predict_proba(X[te])[:,1]; yp=(pp>=th).astype(int); probs[n]=pp
    r=metr(y[te],yp,pp); r["threshold"]=float(th); r["val_F1"]=float(f1_score(y[va],pv>=th)); res[n]=r
    cm=confusion_matrix(y[te],yp); cms[n]=cm.tolist()
    ConfusionMatrixDisplay(cm,display_labels=["No motion","Motion"]).plot(ax=a,cmap="Blues",colorbar=False,values_format="d"); a.set_title(n,fontsize=10)
fig.tight_layout(); fig.savefig("figs/confusion.png"); plt.close()
cm=confusion_matrix(y[te],bp); cms["Baseline (motion in last 5 min)"]=cm.tolist()
# feature importance (RF)
rf=models["Random Forest"]; imp=pd.Series(rf.feature_importances_,FEATS).sort_values()
fig,ax=plt.subplots(figsize=(6.5,3.8)); imp.plot.barh(color="#2a6fb0",ax=ax); ax.set_xlabel("Importance (RF)"); fig.tight_layout(); fig.savefig("figs/importance.png"); plt.close()
# metric comparison bar
mt=pd.DataFrame(res).T[["Accuracy","Precision","Recall","F1"]]
fig,ax=plt.subplots(figsize=(8,3.6)); mt.plot.bar(ax=ax,rot=15,color=["#2a6fb0","#8fb8de","#c0392b","#e0a030"]); ax.set_ylim(0,1); ax.legend(ncol=4,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.15))
plt.setp(ax.get_xticklabels(),ha="right",fontsize=8); fig.tight_layout(); fig.savefig("figs/metrics.png"); plt.close()
# error analysis by hour (best model by F1)
best=max([k for k in models],key=lambda k:res[k]["F1"]); th=res[best]["threshold"]
tt=df.loc[te].copy(); tt["pred"]=(probs[best]>=th).astype(int); tt["err_fn"]=((tt.pred==0)&(tt.target==1)); tt["err_fp"]=((tt.pred==1)&(tt.target==0))
eh=tt.groupby(tt.timestamp.dt.hour)[["err_fn","err_fp"]].mean()*100
fig,ax=plt.subplots(figsize=(8,3.2)); eh.plot(ax=ax,color=["#c0392b","#2a6fb0"]); ax.set_xlabel("Hour of day"); ax.set_ylabel("% of samples"); ax.legend(["False negatives","False positives"],frameon=False)
fig.tight_layout(); fig.savefig("figs/errors_hour.png"); plt.close()
fn_dark=float(tt[tt.is_dark==1].err_fn.mean()*100); fn_day=float(tt[tt.is_dark==0].err_fn.mean()*100)
# control benefit: for the best model, how often would pre-warming (30%->60%) have preceded motion
out=dict(stats=stats,split=split,res=res,cms=cms,best=best,fn_dark=fn_dark,fn_day=fn_day,
         rows_clean=len(df),mode_pct=(modes/len(df)*100).round(1).to_dict(),
         imp=imp.sort_values(ascending=False).round(3).to_dict(),pos_rate=float(y.mean()),
         corr_target=corr["target"].drop("target").round(2).to_dict(),
         motion_pct=float(df.motion.mean()*100),
         period=[str(df.timestamp.min()),str(df.timestamp.max())])
json.dump(out,open("results.json","w"),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))
