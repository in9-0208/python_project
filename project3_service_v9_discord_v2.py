# -*- coding: utf-8 -*-
"""PJ3: PECVD FDC/VM. Streamlit과 독립적으로 실행 가능한 분석 모듈."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, mean_absolute_error, mean_squared_error, r2_score)

# 예측 시점: 메인 증착이 끝나고 POST 계측은 하기 전.
FEATURES = [
    'SiO2 Under SiN depo THK', 'SiO2 Under SiN CMP THK',
    'etch RF reflect power', 'ashing time', 'pre clean chemical flow rate',
    'Chamber', 'Chuck center temp', 'Chamber pressure', 'Precursor',
    'Precursor flow rate', 'RF Power', 'RF reflect Power Max',
    'Main process time', 'PRE PC', 'PRE THK AVG'
]
CATEGORICAL = ['Chamber', 'Precursor']
EXCLUDED = {
    'LOT': '식별자: LOT 단위 분할 및 조회에 사용',
    'WF': '식별자: 웨이퍼 조회에 사용',
    'TKIN time': '시간 순서 분할에 사용',
    'Chuck Edge temp': '제공 CSV에서 단일값',
    'POST THK AVG': '증착 후 계측값 (미래 정보)',
    'EDGE CENTER': '증착 후 계측값 (미래 정보)',
    'POST PC': '증착 후 계측값 (미래 정보)',
    'Depo_THK': '실제 추가 증착량 (정답)',
    'Particle': '실제 Particle 증가량 (정답)',
    'Depo_THK_y': '두께 양·불량 라벨 (정답)',
    'Particle_y': 'Particle 양·불량 라벨 (정답)'
}
TARGETS = ['Depo_THK', 'Particle']

def find_csv_path(base_dir=None):
    # 코드 폴더의 상위 data/, 현재 폴더의 data/, 현재 폴더 순으로 CSV 탐색.
    base = Path(base_dir).resolve() if base_dir is not None else Path(__file__).resolve().parent
    name = 'semi_process_data2.csv'
    candidates = [base.parent / 'data' / name, base / 'data' / name, base / name]
    return next((p for p in candidates if p.is_file()), None)

def load_csv(source=None):
    """원본 컬럼을 유지하고 파생변수만 생성한다."""
    if source is None:
        source = find_csv_path()
        if source is None:
            raise FileNotFoundError('semi_process_data2.csv 파일을 data 폴더에 넣거나 CSV 경로를 지정하세요.')
    df = pd.read_csv(source, encoding='utf-8-sig')
    required = set(FEATURES + ['LOT','WF','TKIN time','POST THK AVG','POST PC'])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError('필수 컬럼 누락: ' + ', '.join(missing))
    for c in required - set(CATEGORICAL + ['LOT']):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    if df[['LOT','WF','TKIN time','PRE THK AVG','POST THK AVG','PRE PC','POST PC']].isna().any().any():
        raise ValueError('LOT/시간/정답 생성에 필요한 계측 데이터에 결측 또는 비수치 값이 있습니다.')
    df['LOT'] = df['LOT'].astype(str)
    df['Depo_THK'] = df['POST THK AVG'] - df['PRE THK AVG']
    df['Particle'] = (df['POST PC'] - df['PRE PC']).clip(lower=0)
    return df

def split_lots(df, method='wafer'):
    """외부 분할 80:20. 기본은 수업 방식의 Wafer 무작위 분할, 옵션은 시간순 LOT 분할."""
    if method=='wafer':
        train,test=train_test_split(df,test_size=0.2,random_state=42)
        return train.copy(),test.copy()
    if method!='lot':
        raise ValueError('분할 방식은 wafer 또는 lot이어야 합니다.')
    lots=df.groupby('LOT')['TKIN time'].min().sort_values(kind='stable').index
    if len(lots)<10:
        raise ValueError('최소 10개 LOT가 필요합니다.')
    a=int(len(lots)*.8)
    train=df[df.LOT.isin(lots[:a])].copy(); test=df[df.LOT.isin(lots[a:])].copy()
    if train['TKIN time'].max()>test['TKIN time'].min():
        raise ValueError('LOT 시간 구간이 겹쳐 시간순 분할을 보장할 수 없습니다.')
    return train,test

def cv_partitions(train, task, target, method='wafer', n_splits=3):
    """Train 내부 CV. LOT 시간순 방식은 과거→미래 expanding window."""
    if method=='lot':
        lots=train.groupby('LOT')['TKIN time'].min().sort_values(kind='stable').index
        for a,b in TimeSeriesSplit(n_splits=n_splits).split(lots):
            yield train[train.LOT.isin(lots[a])].copy(),train[train.LOT.isin(lots[b])].copy()
    elif method=='wafer':
        if task=='FDC':
            y=train[target+'_y']
            if y.value_counts().min()<n_splits or y.nunique()<2:
                raise ValueError('Train 양·불량 수가 3-fold 층화 교차 검증에 부족합니다.')
            iterator=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=42).split(train,y)
        else:
            iterator=KFold(n_splits=n_splits,shuffle=True,random_state=42).split(train)
        for a,b in iterator:
            yield train.iloc[a].copy(),train.iloc[b].copy()
    else:
        raise ValueError('잘못된 CV 분할 방식')

def process_stats(df, column):
    """전체 산포(s)와 LOT 내 합동 표준편차를 구분. LOT가 합리적 부분군인 경우의 추정."""
    x = pd.to_numeric(df[column], errors='coerce').replace([np.inf,-np.inf],np.nan)
    valid = pd.DataFrame({'LOT':df['LOT'], 'x':x}).dropna()
    n = len(valid)
    mean = float(valid.x.mean())
    overall = float(valid.x.std(ddof=1))
    g = valid.groupby('LOT').x.agg(['count','var'])
    dof = int((g['count']-1).sum())
    within = float(np.sqrt(((g['count']-1)*g['var'].fillna(0)).sum()/dof)) if dof>0 else np.nan
    return {'N':n, 'Mean':mean, 'Std overall':overall, 'Std within LOT':within,
            'LCL':mean-3*overall, 'UCL':mean+3*overall}

def capability(df, column, lsl=None, usl=None):
    """Cp/Cpk는 LOT 내 산포, Pp/Ppk는 전체 산포. 단측 규격은 Cpu/Cpl만 계산."""
    for v in (lsl,usl):
        if v is not None and not np.isfinite(v):
            raise ValueError('규격값은 유한한 숫자여야 합니다.')
    if lsl is not None and usl is not None and lsl>=usl:
        raise ValueError('LSL은 USL보다 작아야 합니다.')
    out=process_stats(df,column)
    out.update({'LSL':lsl,'USL':usl})
    for stdkey,keys in [('Std within LOT',('Cp','Cpu','Cpl','Cpk')),
                        ('Std overall',('Pp','Ppu','Ppl','Ppk'))]:
        sigma=out[stdkey]; mean=out['Mean']
        width,up,low,index=keys
        if not np.isfinite(sigma) or sigma<=0:
            out.update(dict.fromkeys(keys,np.nan)); continue
        a=(usl-mean)/(3*sigma) if usl is not None else np.nan
        b=(mean-lsl)/(3*sigma) if lsl is not None else np.nan
        out[width]=(usl-lsl)/(6*sigma) if lsl is not None and usl is not None else np.nan
        out[up],out[low]=a,b
        values=[x for x in (a,b) if np.isfinite(x)]
        out[index]=min(values) if values else np.nan
    x=pd.to_numeric(df[column],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna()
    if len(x) and (lsl is not None or usl is not None):
        bad=pd.Series(False,index=x.index)
        if lsl is not None: bad |= x<lsl
        if usl is not None: bad |= x>usl
        out['Spec out (%)']=100*bad.mean()
    else:
        out['Spec out (%)']=np.nan
    return out

def reverse_spec(df, column, goal=1.33, side='both'):
    """LOT 내 추정 산포 기준 역산. 실제 제품 규격 아님; 같은 데이터에서 Cpk=goal."""
    if not np.isfinite(goal) or goal<=0:
        raise ValueError('목표 Cpk는 양수여야 합니다.')
    stat=process_stats(df,column); s=stat['Std within LOT']; m=stat['Mean']
    if not np.isfinite(s) or s<=0 or not np.isfinite(m):
        raise ValueError(f'{column}: LOT 내 산포가 없거나 계산 불가하여 역산할 수 없습니다.')
    delta=3*s*goal
    if side not in ('both','upper','lower'):
        raise ValueError('지원하지 않는 규격 방향')
    return (None if side=='upper' else m-delta, None if side=='lower' else m+delta)

def label_splits(parts, sigma=3.0, mode='sigma', specs=None, goal=1.33):
    """Train 기준 또는 사전 입력 Spec으로 라벨을 만들고 전 분할에 동일 적용."""
    if not np.isfinite(sigma) or sigma<=0:
        raise ValueError('Sigma는 양수여야 합니다.')
    if mode not in ('sigma','manual','cpk'):
        raise ValueError('지원하지 않는 라벨링 모드')
    parts = tuple(p.copy() for p in parts)
    rows = []
    for target in TARGETS:
        stat=process_stats(parts[0],target)
        mean,std=stat['Mean'],stat['Std overall']
        if mode=='sigma':
            # v2의 통계 라벨링 그대로 유지 (제품 Spec이 아님).
            lo,hi=mean-sigma*std,mean+sigma*std
        elif mode=='manual':
            if specs is None or target not in specs:
                raise ValueError(f'{target}의 임시 Spec을 입력하세요.')
            lo,hi=specs[target]
        else:
            lo,hi=reverse_spec(parts[0],target,goal,'upper' if target=='Particle' else 'both')
        if lo is None and hi is None:
            raise ValueError(f'{target}: 최소 한쪽 규격이 필요합니다.')
        if any(v is not None and not np.isfinite(v) for v in (lo,hi)):
            raise ValueError(f'{target}: 유한한 라벨링 기준이 필요합니다.')
        if lo is not None and hi is not None and lo>=hi:
            raise ValueError(f'{target}: LSL은 USL보다 작아야 합니다.')
        for p in parts:
            bad=pd.Series(False,index=p.index)
            if lo is not None: bad |= p[target]<lo
            if hi is not None: bad |= p[target]>hi
            p[target+'_y']=bad.astype(int)
        # sigma 기준은 Spec으로 취급하지 않으므로 Cp/Cpk를 계산하지 않음.
        cap=capability(parts[0],target,lo if mode!='sigma' else None,hi if mode!='sigma' else None)
        rows.append({'Target':target,'Mode':mode,'Lower':lo,'Upper':hi,**cap})
    return parts, pd.DataFrame(rows)

def feature_audit(df):
    return pd.DataFrame([{'Column':c, '사용': '입력 후보' if c in FEATURES else '제외',
                          '이유': '예측 시점에 확보 가능' if c in FEATURES else EXCLUDED.get(c,'입력 허용 목록 외'),
                          '고유값':df[c].nunique(), '결측':int(df[c].isna().sum())} for c in df.columns])

def preprocess(features):
    num = [c for c in features if c not in CATEGORICAL]
    cat = [c for c in features if c in CATEGORICAL]
    transformers=[]
    if num:
        transformers.append(('num',Pipeline([('imputer',SimpleImputer(strategy='median')),
                                            ('scale',StandardScaler())]),num))
    if cat:
        transformers.append(('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
                                            ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat))
    return ColumnTransformer(transformers, remainder='drop')

def candidate_models(task, y):
    """수업 모델 구성 유지. XGBoost/LightGBM 미설치 시 명시적으로 제외."""
    omitted=[]
    if task=='FDC':
        ratio=max(1.0,float((y==0).sum())/max(1,int((y==1).sum())))
        models={
            'Logistic Regression':LogisticRegression(C=0.5,class_weight='balanced',max_iter=1000,random_state=42),
            'KNN':KNeighborsClassifier(n_neighbors=7),
            'Random Forest':RandomForestClassifier(n_estimators=100,max_depth=8,min_samples_leaf=5,
                                                   class_weight='balanced',random_state=42,n_jobs=2)}
    else:
        models={
            'Linear Regression':LinearRegression(),
            'Ridge':Ridge(alpha=10.0),
            'Lasso':Lasso(alpha=1.0,max_iter=5000),
            'ElasticNet':ElasticNet(alpha=1.0,l1_ratio=0.5,max_iter=5000),
            'Random Forest':RandomForestRegressor(n_estimators=100,max_depth=6,min_samples_leaf=5,random_state=42,n_jobs=2)}
    try:
        from xgboost import XGBClassifier, XGBRegressor
        common=dict(n_estimators=100,learning_rate=.05,max_depth=4,random_state=42,n_jobs=2)
        models['XGBoost']=XGBClassifier(**common,scale_pos_weight=ratio,eval_metric='logloss') if task=='FDC' else XGBRegressor(**common)
    except ImportError:
        omitted.append('XGBoost')
    try:
        from lightgbm import LGBMClassifier,LGBMRegressor
        common=dict(n_estimators=100,learning_rate=.05,num_leaves=15,min_child_samples=10,verbosity=-1,random_state=42,n_jobs=2)
        models['LightGBM']=LGBMClassifier(**common,class_weight='balanced') if task=='FDC' else LGBMRegressor(**common)
    except ImportError:
        omitted.append('LightGBM')
    return models, omitted

def metrics(task,y,p):
    if task=='FDC':
        return {'Accuracy':accuracy_score(y,p),'Precision':precision_score(y,p,zero_division=0),
                'Recall':recall_score(y,p,zero_division=0),'F1':f1_score(y,p,zero_division=0)}
    return {'MAE':mean_absolute_error(y,p),'RMSE':float(np.sqrt(mean_squared_error(y,p))),'R2':r2_score(y,p)}

def balance_train(train, task, ycol, balance):
    if balance not in ('weighted','1:1'):
        raise ValueError('잘못된 불균형 처리 방법')
    if task=='FDC' and balance=='1:1':
        normal=train[train[ycol]==0]; abnormal=train[train[ycol]==1]
        n=min(len(normal),len(abnormal))
        return pd.concat([normal.sample(n=n,random_state=42),
                          abnormal.sample(n=n,random_state=42)]).sample(frac=1,random_state=42)
    return train

def train_models(parts, task, target, features=None, balance='weighted',
                 method='wafer', sigma=3.0, mode='sigma', specs=None, goal=1.33):
    """80% Train 내부 CV 모델 선정 → 전체 Train 재학습 → 독립 Test 평가."""
    if task not in ('FDC','VM') or target not in TARGETS:
        raise ValueError('잘못된 task 또는 target')
    features=list(FEATURES if features is None else features)
    if not features or not set(features)<=set(FEATURES):
        raise ValueError('예측 시점에 사용 가능한 입력 변수만 선택하세요.')
    train,test=parts
    ycol=target+'_y' if task=='FDC' else target
    if task=='FDC' and train[ycol].nunique()<2:
        raise ValueError('Train에 양품·불량이 모두 필요합니다. Sigma 또는 Spec 기준을 확인하세요.')
    models,omitted=candidate_models(task,train[ycol])
    folds=[]; fold_info=[]
    for i,(tr,va) in enumerate(cv_partitions(train,task,target,method),1):
        # 해당 Fold의 학습 데이터만으로 데이터 기반 라벨 경계를 재계산.
        if task=='FDC':
            (tr,va),bounds=label_splits((tr,va),sigma,mode,specs,goal)
            row=bounds.loc[bounds.Target==target].iloc[0]
            if tr[ycol].nunique()<2 or va[ycol].nunique()<2:
                raise ValueError(f'CV Fold {i}의 라벨에 양품·불량이 모두 필요합니다. 기준 또는 분할 방식을 검토하세요.')
            fold_info.append({'Fold':i,'Train N':len(tr),'Validation N':len(va),
                              'Train Bad':int(tr[ycol].sum()),'Validation Bad':int(va[ycol].sum()),
                              'Lower':row.Lower,'Upper':row.Upper})
        else:
            fold_info.append({'Fold':i,'Train N':len(tr),'Validation N':len(va)})
        fit_tr=balance_train(tr,task,ycol,balance)
        folds.append((tr,va,fit_tr))
    rows=[]; errors={}
    primary='F1' if task=='FDC' else 'R2'
    for name in models:
        try:
            fold_train=[]; fold_val=[]
            for tr,va,fit_tr in folds:
                estimator=candidate_models(task,fit_tr[ycol])[0][name]
                pipe=Pipeline([('preprocess',preprocess(features)),('model',estimator)])
                pipe.fit(fit_tr[features],fit_tr[ycol])
                fold_train.append(metrics(task,tr[ycol],pipe.predict(tr[features])))
                fold_val.append(metrics(task,va[ycol],pipe.predict(va[features])))
            tm=pd.DataFrame(fold_train).mean(); vm=pd.DataFrame(fold_val).mean()
            rows.append({'Model':name,**{'Train '+k:v for k,v in tm.items()},
                         **{'Validation '+k:v for k,v in vm.items()},
                         'Validation '+primary+' Std':float(pd.DataFrame(fold_val)[primary].std(ddof=1)),
                         'Gap (Train - Validation)':tm[primary]-vm[primary]})
        except Exception as e:
            errors[name]=str(e)
    if not rows:
        raise RuntimeError(f'모델 학습 실패: {errors}')
    results=pd.DataFrame(rows).sort_values('Validation '+primary,ascending=False).reset_index(drop=True)
    best=results.loc[0,'Model']
    fit_train=balance_train(train,task,ycol,balance)
    estimator=candidate_models(task,fit_train[ycol])[0][best]
    pipe=Pipeline([('preprocess',preprocess(features)),('model',estimator)])
    pipe.fit(fit_train[features],fit_train[ycol])
    pred=pipe.predict(test[features]); actual=test[ycol].to_numpy()
    detail=test[['LOT','WF','TKIN time',target]].copy()
    detail['Actual']=actual; detail['Predicted']=pred
    if task=='FDC':
        detail['Result']=np.select([(actual==1)&(pred==1),(actual==0)&(pred==1),
                                    (actual==1)&(pred==0)],['TP','FP','FN'],default='TN')
    else:
        detail['Residual']=actual-pred
    cm=confusion_matrix(actual,pred,labels=[0,1]) if task=='FDC' else None
    # 영향도: 트리 중요도 또는 표준화 계수 절댓값, 인과관계는 아님.
    est=pipe.named_steps['model']; names=pipe.named_steps['preprocess'].get_feature_names_out()
    values=getattr(est,'feature_importances_',None)
    if values is None and hasattr(est,'coef_'):
        values=np.abs(np.asarray(est.coef_).reshape(-1))
    importance=pd.DataFrame({'Feature':names,'Importance':values}).sort_values('Importance',ascending=False) if values is not None else pd.DataFrame()
    return dict(results=results,best=best,model=pipe,test_metrics=metrics(task,actual,pred),
                detail=detail,confusion=cm,importance=importance,omitted=omitted,errors=errors,
                features=features,task=task,target=target,fit_rows=len(fit_train),balance=balance,
                fold_info=pd.DataFrame(fold_info),method=method)

def binary_model(parts,target,features=None):
    return train_models(parts,'FDC',target,features)

def linear_model(parts,target,features=None):
    return train_models(parts,'VM',target,features)

def predict_one(result, values):
    data=pd.DataFrame([values],columns=result['features'])
    return result['model'].predict(data)[0]

#%% ---- v6 EDA (기존 학습/검증/예측 함수와 독립)
def eda_numeric_columns(df):
    """식별자/시간/라벨 제외. 상수도 기초통계에는 표시."""
    return [c for c in df.select_dtypes(include='number').columns
            if c not in ('WF','TKIN time') and not c.endswith('_y')]

def eda_clean(series):
    return pd.to_numeric(series,errors='coerce').replace([np.inf,-np.inf],np.nan)

def eda_summary(df):
    rows=[]
    for c in eda_numeric_columns(df):
        x=eda_clean(df[c]); mean=x.mean(); sd=x.std()
        # 섭씨 온도 등 간격 척도에서 CV 해석은 부적절.
        cv=100*sd/mean if mean>0 and x.min()>=0 and 'temp' not in c.lower() else np.nan
        rows.append({'Column':c,'N':int(x.count()),'Missing':int(x.isna().sum()),
                     'Unique':int(x.nunique()),'Mean':mean,'Median':x.median(),
                     'Std':sd,'Min':x.min(),'Q1':x.quantile(.25),'Q3':x.quantile(.75),
                     'Max':x.max(),'Range':x.max()-x.min(),'CV (%)':cv})
    return pd.DataFrame(rows)

def eda_group_stats(df, target, group_cols):
    """선택한 Output의 그룹별 분포와 현재 Label 기준 이탈률."""
    if isinstance(group_cols,str): group_cols=[group_cols]
    # 결측 그룹도 누락하지 않음.
    work=df[group_cols+[target]+([target+'_y'] if target+'_y' in df else [])].copy()
    work[target]=eda_clean(work[target])
    g=work.groupby(group_cols,dropna=False,observed=True)
    out=g[target].agg(N='count',Mean='mean',Median='median',Std='std',Min='min',Max='max')
    out['Q1']=g[target].quantile(.25)
    out['Q3']=g[target].quantile(.75)
    if target+'_y' in work:
        out['Bad']=g[target+'_y'].sum()
        out['Bad (%)']=100*g[target+'_y'].mean()
    return out.reset_index()

def eda_lot_trend(df, target):
    result=eda_group_stats(df,target,['LOT'])
    times=df.groupby('LOT')['TKIN time'].min().rename('TKIN time')
    return result.merge(times,on='LOT').sort_values(['TKIN time','LOT']).reset_index(drop=True)

def eda_correlations(df, columns, method='pearson'):
    x=pd.DataFrame({c:eda_clean(df[c]) for c in columns})
    usable=[c for c in x.columns if x[c].nunique()>1]
    return x[usable].corr(method=method,min_periods=3)

def eda_label_compare(df, target):
    """라벨별 입력 Feature의 기술통계. 표준화 평균차: 관측 전체 표준편차 기준."""
    label=target+'_y'
    if label not in df:
        raise ValueError('라벨이 생성되지 않은 데이터입니다.')
    rows=[]
    for c in FEATURES:
        if c in CATEGORICAL: continue
        x=eda_clean(df[c])
        good=x[df[label]==0]; bad=x[df[label]==1]; sd=x.std()
        delta=bad.mean()-good.mean()
        rows.append({'Feature':c,'Good N':good.count(),'Bad N':bad.count(),
                     'Good mean':good.mean(),'Bad mean':bad.mean(),
                     'Good median':good.median(),'Bad median':bad.median(),
                     'Good std':good.std(),'Bad std':bad.std(),
                     'Bad - Good':delta,
                     'Standardized difference':delta/sd if pd.notna(sd) and sd>0 else np.nan})
    out=pd.DataFrame(rows)
    return out.sort_values('Standardized difference',key=lambda s:s.abs(),ascending=False,na_position='last')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',nargs='?',default=None)
    parser.add_argument('--sigma',type=float,default=3.)
    args=parser.parse_args()
    df=load_csv(args.csv)
    parts,limits=label_splits(split_lots(df),args.sigma)
    print(limits.to_string(index=False))
    for task in ('FDC','VM'):
        for target in TARGETS:
            result=train_models(parts,task,target,sigma=args.sigma)
            print('\n',task,target,' / Best:',result['best'])
            print(result['results'].round(4).to_string(index=False))
            print('Test:',result['test_metrics'],'Omitted:',result['omitted'],'Errors:',result['errors'])


#%% ---- Discord Interlock Alarm & Adjustment Guide
import json
import urllib.request
import urllib.error
from datetime import datetime

def _clean_feature_name(raw_name):
    for prefix in ('num__', 'cat__'):
        if raw_name.startswith(prefix):
            return raw_name[len(prefix):]
    return raw_name

def format_limit_str(lower=None, upper=None, target='Depo_THK'):
    unit = ' Å' if target == 'Depo_THK' else ''
    lo_ok = lower is not None and np.isfinite(lower)
    hi_ok = upper is not None and np.isfinite(upper)
    if lo_ok and hi_ok:
        return f'{lower:,.2f} ~ {upper:,.2f}{unit}'
    if hi_ok:
        return f'≤ {upper:,.2f}{unit}'
    if lo_ok:
        return f'≥ {lower:,.2f}{unit}'
    return '미설정'

# 현재 공정에서 직접 조절 불가능한 이전 공정/유입/설비 모니터링 변수 안내 문구
UPSTREAM_OR_MONITOR_NOTES = {
    'PRE PC': '이전 공정 유입 파티클 수치 (현재 공정 제어 불가 · 이전 공정/세정 단계 점검 필요)',
    'PRE THK AVG': '이전 공정 완료 두께 (현재 공정 제어 불가 · 선행 공정 두께 편차 확인 필요)',
    'SiO2 Under SiN depo THK': '하부막 증착 두께 (현재 공정 제어 불가 · 선행 증착 공정 점검 필요)',
    'SiO2 Under SiN CMP THK': '하부막 CMP 두께 (현재 공정 제어 불가 · 선행 CMP 공정 점검 필요)',
    'etch RF reflect power': '이전 Etch 공정 반사 전력 (현재 공정 제어 불가 · 선행 식각 설비 점검 필요)',
    'RF reflect Power Max': '설비 반사 전력 최대값 (직접 제어 변수 아님 · RF Matcher/챔버 상태 점검 필요)',
}

def suggest_adjustments(result, values=None, train_df=None, target=None, top_k=3):
    """중요 Feature를 [현재 공정 제어 가능 인자]와 [이전 공정/모니터링 인자]로 구분해 가이드 생성."""
    importance = result.get('importance', pd.DataFrame())
    target = target or result.get('target', 'Depo_THK')
    lines = []
    if importance is None or importance.empty:
        return '선정 모델이 Feature 중요도를 제공하지 않아 자동 권고 인자를 산출할 수 없습니다. (수동 레시피 점검 필요)'
    ycol = target + '_y'
    good_df = train_df[train_df[ycol] == 0] if (train_df is not None and ycol in train_df.columns) else train_df
    seen = []
    for raw_name in importance['Feature'].tolist():
        base = _clean_feature_name(raw_name)
        matched = None
        if base in FEATURES:
            matched = base
        else:
            for c in CATEGORICAL:
                if base.startswith(c + '_'):
                    matched = c
                    break
        if matched and matched not in seen:
            seen.append(matched)
        if len(seen) >= top_k:
            break
    for feat in seen:
        if feat in UPSTREAM_OR_MONITOR_NOTES:
            cur = values.get(feat) if values is not None else None
            note = UPSTREAM_OR_MONITOR_NOTES[feat]
            if cur is not None and np.isfinite(cur):
                g_med_str = ''
                if good_df is not None and feat in good_df.columns:
                    g_med = float(pd.to_numeric(good_df[feat], errors='coerce').median())
                    if np.isfinite(g_med):
                        g_med_str = f' / 양품 중앙값: {g_med:,.2f}'
                lines.append(f'• {feat} (확인): 현재 `{cur:,.2f}`{g_med_str} → {note}')
            else:
                lines.append(f'• {feat} (확인): {note}')
        elif feat in CATEGORICAL:
            cur = values.get(feat, '—') if values is not None else '—'
            if good_df is not None and feat in good_df.columns and not good_df[feat].dropna().empty:
                mode_val = good_df[feat].mode().iloc[0]
                lines.append(f'• {feat}: 현재 `{cur}` (양품 최빈 조건: `{mode_val}` 확인 권장)')
            else:
                lines.append(f'• {feat}: 현재 `{cur}` (설비/전구체 상태 점검 권장)')
        else:
            cur = values.get(feat) if values is not None else None
            if good_df is not None and feat in good_df.columns and cur is not None and np.isfinite(cur):
                g_med = float(pd.to_numeric(good_df[feat], errors='coerce').median())
                diff = cur - g_med
                if abs(diff) < 1e-6:
                    direction = '양품 중앙값 수준 유지 (타 인자 우선 점검)'
                elif diff > 0:
                    direction = f'양품 중앙값({g_med:,.2f}) 부근 하향 검토'
                else:
                    direction = f'양품 중앙값({g_med:,.2f}) 부근 상향 검토'
                lines.append(f'• {feat} (조절): 현재 `{cur:,.2f}` → {direction}')
            else:
                lines.append(f'• {feat}: 주요 영향 인자 (조건 점검 권장)')
    lines.append('*(통계적 중요도·양품 중앙값 기반 참고 가이드이며 인과관계 보증 아님)*')
    return '\n'.join(lines)

def send_discord_alarm(webhook_url, info):
    """불량 예측 시 Discord 웹후크로 Interlock 알람 Embed 전송."""
    url = (webhook_url or '').strip()
    if not url or not url.startswith(('https://discord.com/api/webhooks/', 'https://discordapp.com/api/webhooks/')):
        return False, '올바른 Discord 웹후크 URL을 입력해 주세요.'
    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    embed = {
        'title': f"🚨 [INTERLOCK] {info.get('target', 'Unknown')} 불량 예측",
        'color': 0xE74C3C,
        'fields': [
            {'name': '시점 (TKIN time)', 'value': str(info.get('time', '—')), 'inline': True},
            {'name': 'LOT / WF', 'value': f"{info.get('lot', '—')} / WF {info.get('wf', '—')}", 'inline': True},
            {'name': '불량 유형', 'value': str(info.get('target', '—')), 'inline': True},
            {'name': 'Control Limit', 'value': str(info.get('limit_str', '—')), 'inline': True},
            {'name': '현재 / 예측 값', 'value': str(info.get('value_str', '—')), 'inline': True},
            {'name': '구분 (모델)', 'value': str(info.get('source', '—')), 'inline': True},
            {'name': '권장 확인 / 수정 인자', 'value': str(info.get('guide', '—')), 'inline': False},
        ],
        'footer': {'text': f'PJ3 PECVD FDC/VM Interlock · 발송 시각: {now_str}'},
    }
    payload = json.dumps({'embeds': [embed]}).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=payload,
        headers={'Content-Type': 'application/json', 'User-Agent': 'PJ3-FDC-Bot/1.0'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status in (200, 204):
                return True, 'Discord 알람이 정상 발송되었습니다.'
            return False, f'전송 실패 (HTTP {resp.status})'
    except urllib.error.HTTPError as e:
        return False, f'HTTP 오류 ({e.code}): 웹후크 URL 또는 채널 상태를 확인하세요.'
    except Exception as e:
        return False, f'전송 오류: {e}'
