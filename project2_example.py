# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 10:18:43 2026

"""

from pathlib import Path
import pandas as pd
import openpyxl
from scipy import stats
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ==============================================================================
# [추가 1] 웨이퍼 Heatmap 시각화를 위한 라이브러리 임포트
# ==============================================================================
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 공통 그래프 스타일 (설치된 한글 폰트 사용)
def configure_plot_style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ["Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "AppleGothic"]
    font = next((f for f in candidates if f in available), None)
    plt.rcParams.update({
        "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.labelsize": 12, "xtick.labelsize": 10,
        "ytick.labelsize": 10, "legend.fontsize": 10,
        "font.size": 10, "axes.unicode_minus": False,
    })
    if font:
        plt.rcParams["font.family"] = font

configure_plot_style()
from scipy.interpolate import griddata
# ==============================================================================

# %% 1.EDA (데이터 탐색) df_pecvd, df_waf, df_recipe
# [통합] 상대경로 우선, 기존 D:/pyworkspace/data 경로도 지원
# 설비 데이터 파일명의 기존 오타 버전도 지원
_DATA_DIRS = (Path(__file__).resolve().parent / "data", Path("data"), Path("D:/pyworkspace/data"))

def _data_path(*names):
    for directory in _DATA_DIRS:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return _DATA_DIRS[0] / names[0]

PATH_PECVD = _data_path("pjt2_eqp_parameters.xlsx", "pjt2_eqp_paramters.xlsx")
PATH_COORD = _data_path("pjt2_coordinate.xlsx")
PATH_THK = _data_path("pjt2_thickness.xlsx")


def load_data(stepname='Depo'):

    df_all = pd.read_excel(PATH_PECVD, engine='openpyxl')
    
    # df_all.columns
    df_pecvd = df_all[df_all['chA_VIR_Step_Name']=='Depo']

    df_pecvd.dropna(axis=1, inplace=True)
    
    df_pecvd = df_pecvd[df_pecvd["chA_AO_mfc2_setpoint_Si2H6"] != 0]
    
    # Auto 2250 0
    df_pecvd['chA_VIR_APC_Setpoint'] \
        =df_pecvd['chA_VIR_APC_Setpoint'].str.split(' ').str[1]
    df_pecvd['chA_VIR_APC_Setpoint']=\
            df_pecvd['chA_VIR_APC_Setpoint'].astype('int')

    df_pecvd = df_pecvd.drop(columns=
                [c for c in df_pecvd.columns if df_pecvd[c].nunique() <= 1])

    df_pecvd = df_pecvd.reset_index()
    
    # wafer 자료
    df_coor = pd.read_excel(PATH_COORD, engine='openpyxl')
    df_thk = pd.read_excel(PATH_THK, engine='openpyxl')
    
    # df_thk.columns
    df_thk.columns = [s.strip() for s in df_thk.columns]

    df_waf = pd.concat([df_coor, df_thk.iloc[:, 1:]], axis=1)
    df_recipe = setpoint_pro(df_pecvd, df_waf)
    df_recipe['WaferNo']=df_recipe['WaferNo'].str.split('_').str[3]

    return df_pecvd, df_waf, df_recipe


# %% [v11] EDA 화면 전용 함수 (원본 데이터 및 분석 계산식 유지)
def eda_format_value(value):
    """수치 표시만 최대 소수점 둘째 자리로 제한합니다."""
    if pd.isna(value):
        return '-'
    if isinstance(value, (float, np.floating, int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        if isinstance(value, (int, np.integer)):
            return str(value)
        text = f'{value:.2f}'.rstrip('0').rstrip('.')
        return '0' if text == '-0' else text
    return str(value)


def eda_overview_pro(df, max_values=5):
    rows = []
    for col, series in df.items():
        values = series.dropna().unique()
        shown = ', '.join(eda_format_value(v) for v in values[:max_values])
        if len(values) > max_values:
            shown += ', ...'
        rows.append({'Column': str(col), 'Unique Count': len(values),
                     'Unique Values': shown or '-'})
    return pd.DataFrame(rows, columns=['Column', 'Unique Count', 'Unique Values'])


def eda_statistics_pro(df):
    rows = []
    for col, series in df.select_dtypes(include='number').items():
        rows.append({'Column': str(col), 'Count': int(series.count()),
                     'Mean': series.mean(), 'Std': series.std(ddof=1),
                     'Min': series.min(), 'Median': series.median(),
                     'Max': series.max()})
    return pd.DataFrame(rows, columns=['Column', 'Count', 'Mean', 'Std',
                                       'Min', 'Median', 'Max'])


def eda_preview_pro(df):
    """미리보기 표에서만 숫자 서식을 적용합니다."""
    numeric = df.select_dtypes(include='number').columns.tolist()
    return df.style.format(eda_format_value, subset=numeric, na_rep='-')


def setpoint_pro(df_pecvd, df_waf):
    setpoint=[
    'chA_VIR_Recipe_Name', # Recipe_Name    문자형식이고 시계열시 순서가 1 ~ 18이 아님 2,3,4,5,     18, 1 ?
    'chA_AO_mfc2_setpoint_Si2H6', # 가스유랑 Si2H6    시투에이치식스  다이 실란
    'chA_AO_mfc3_setpoint_N2O',  # N2O O는 영문 대문자 산화막(Si2H6)·질화/산질화막 특성이나 증착률, 웨이퍼 간 균일도(Uniformity)에 영향
    'chA_AO_mfc10_setpoint_TN2', #TN2
    'chA_VIR_APC_Setpoint',  # Pressure
    'USER RF SET',   #Power   기존 recipe랑 다름
    'chA_VIR_Heater_Temp_Set' ]  #Temp        
   
    flow = ['chA_AI_mfc2_flow_Si2H6', # Si2H6
           'chA_AI_mfc3_flow_N2O',   # N2O는 화학식으로 아산화질소(Nitrous Oxide)
           'chA_AI_mfc10_flow_TN2', 
           'chA_AI_Manometer_Pressure',
           'FORWARD POWER',   #Power
           'chA_VIR_Heater_Temp'  #Temp  
           ]
    
    df_t=df_pecvd[setpoint+flow]
    # 컬럼명 수정  
    df_t.columns=['WaferNo', 'rep_Si2H6', 'rep_N2O', 'rep_TN2', 'rep_Pressure', 'rep_Power', 'rep_Temp',
                  'flow_Si2H6', 'flow_N2O', 'flow_TN2', 'flow_Pressure', 'flow_Power', 'flow_Temp']
    
    
    tmean_list=[]
    cmean_list=[]
    unif_list=[]
    for w in df_t['WaferNo']:  #'chA_VIR_Recipe_Name'
        wno=w.split('_')[3]
        tdf = df_waf['Run#'+wno]

        # tdf = df_waf['Run#'+'1']
        cmean=tdf.iloc[:25].mean()
        tmean=tdf.mean()
        tuni=(tdf.max()-tdf.min())/(tdf.max()+tdf.min())*100
        tmean_list.append(tmean)
        cmean_list.append(cmean)  #center mean 0 ~ 24까지
        unif_list.append(tuni)
    df_t['waf_mean']=tmean_list
    df_t['waf_cmean']=cmean_list
    df_t['waf_uniformity']=unif_list
    
    
    #df_t  (547, 16)
    return df_t


'''
df_pecvd, df_waf, df_recipe=load_data() #f9

'''

# %%
def anova_pro(df_waf, target):
    # [v12] 기존 일원분산분석 유지, 기준 웨이퍼 자신은 제외
    ref = pd.to_numeric(df_waf[target], errors='coerce').dropna()
    records = []
    for col in df_waf.columns[3:]:
        if col == target:
            continue
        values = pd.to_numeric(df_waf[col], errors='coerce').dropna()
        if len(values) >= 2 and len(ref) >= 2:
            f_val, p_val = stats.f_oneway(values, ref)
        else:
            f_val, p_val = np.nan, np.nan
        records.append({'Wafer ID': col, 'Mean (Å)': values.mean(),
                        'ΔThickness (Å)': values.mean() - ref.mean(),
                        'F-value': f_val, 'p-value': p_val})
    columns = ['Wafer ID', 'Mean (Å)', 'ΔThickness (Å)', 'F-value', 'p-value']
    return pd.DataFrame(records, columns=columns).set_index('Wafer ID').sort_values(
        'F-value', kind='stable')


def anova_boxplot_pro(df_waf):
    # 전체 웨이퍼 두께 분포 (Target과 독립)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    wafers = df_waf.columns[3:].tolist()
    data = [pd.to_numeric(df_waf[c], errors='coerce').dropna().to_numpy() for c in wafers]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.boxplot(data, patch_artist=True, showmeans=True,
               boxprops=dict(facecolor='#a4c5e2', edgecolor='#527699'),
               medianprops=dict(color='#334155', linewidth=1.5),
               meanprops=dict(marker='o', markerfacecolor='#d9534f',
                              markeredgecolor='#d9534f', markersize=4))
    ax.set_xticks(np.arange(1, len(wafers)+1))
    ax.set_xticklabels(wafers, rotation=45, ha='right', rotation_mode='anchor')
    ax.set_xlabel('Wafer ID')
    ax.set_ylabel('Thickness (Å)')
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor='#a4c5e2', edgecolor='#527699', label='IQR'),
                        Line2D([0], [0], color='#334155', label='Median'),
                        Line2D([0], [0], marker='o', color='#d9534f', linestyle='None', label='Mean')],
               loc='upper center', ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def anova_result_plot(result, target, alpha=0.05):
    # F-value / p-value 독립 Y축, 공통 X축
    from matplotlib.lines import Line2D
    x = np.arange(len(result))
    f = result['F-value'].to_numpy(dtype=float)
    p = result['p-value'].to_numpy(dtype=float)
    fig, (ax_f, ax_p) = plt.subplots(2, 1, sharex=True, figsize=(14, 7),
                                     gridspec_kw={'height_ratios': [1, 1]})
    finite_f = np.isfinite(f)
    bars = ax_f.bar(x[finite_f], f[finite_f], color='#78a9cf', width=0.65)
    ax_f.bar_label(bars, fmt='%.2f', padding=3, fontsize=9)
    ax_f.margins(y=0.18)
    ax_f.set_ylim(bottom=0)
    for j in x[np.isinf(f)]:
        ax_f.text(j, 0.95, '∞', transform=ax_f.get_xaxis_transform(), ha='center')
    ax_f.set_ylabel('F-value')
    ax_f.set_title(f'ANOVA Result | Target: {target}', loc='left')
    ax_p.plot(x, p, color='#94a3b8', linewidth=1.3)
    valid = np.isfinite(p)
    reject = valid & (p < alpha)
    keep = valid & ~reject
    ax_p.scatter(x[keep], p[keep], color='#3679bf', s=30, zorder=3)
    ax_p.scatter(x[reject], p[reject], color='#d9534f', s=30, zorder=3)
    ax_p.axhline(alpha, color='#dc2626', linestyle='--', linewidth=1.3)
    ax_p.set_ylim(0, min(1.05, max(alpha, np.max(p[valid]) if valid.any() else alpha)*1.16))
    ax_p.set_ylabel('p-value')
    ax_p.set_xlabel('Wafer ID')
    ax_p.set_xticks(x)
    ax_p.set_xticklabels(result.index, rotation=45, ha='right', rotation_mode='anchor')
    for ax in (ax_f, ax_p):
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    fig.legend(handles=[Line2D([0],[0], marker='o', color='#3679bf', linestyle='None', label='p ≥ α'),
                        Line2D([0],[0], marker='o', color='#d9534f', linestyle='None', label='p < α'),
                        Line2D([0],[0], color='#dc2626', linestyle='--', label=f'α = {alpha:.2f}')],
               loc='upper center', ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig

'''
af_sorted=anova_pro(df_waf, 'Prerun1')
'''

# %% cpk

def cpk_pro(df_recipe, diff):           # diff는 공정 recipe 값과 실제 flow 값 간의 차이 / df로 쓰면 F9가 안되니 df_recipe로 선언!

    def calc_cpk(sr_mean, sr_std, sr_count, usl, lsl):
    # 표준편차가 0, NaN 또는 표본 부족인 경우
        if pd.isna(sr_std) or sr_std == 0 or sr_count < 2 or usl <= lsl:
            cp = float('nan')
            k = float('nan')
            cpk = float('nan')

        else:
            # 규격 중심값
            center = (usl + lsl) / 2

            # Cp : 잠재 공정능력지수
            cp = (usl - lsl) / (6 * sr_std)

            # K : 평균 중심 치우침도
            k = abs(sr_mean - center) / ((usl - lsl) / 2)

            # Cpk : 실제 공정능력지수
            cpu = (usl - sr_mean) / (3 * sr_std)
            cpl = (sr_mean - lsl) / (3 * sr_std)
            cpk = min(cpu, cpl)

        return cp, k, cpk
    
    cols = df_recipe.columns
    li_rep = [ x for x in cols if 'rep' in x] 
    li_flow = [ x for x in cols if 'flow' in x] 
    
    result_group = []
    for key_rep, df_rep in df_recipe.groupby(li_rep):
        result_group.append(list(key_rep))
        # print(key_rep, len(df_rep))
        
    results = []
    for sp_col, act_col in zip(li_rep, li_flow):     # li_rep과 li_flow는 열 개수 같으므로 묶을 수 있고, 그걸로 sp_col, act_col 불러옴
        # Setpoint가 유효한 행 기준 예시
        sub = df_recipe[['WaferNo', sp_col, act_col]].dropna() # null 값 혹시라도 있으면 dropna로 처리
        sp_col_unique = sub[sp_col].unique()         # recipe 기준) recipe의 unique 값을 찾는 것 
        print(sp_col_unique)
        # ['rep_Si2H6', 'rep_N2O', 'rep_TN2', 'rep_Pressure', 'rep_Power', 'rep_Temp'] ← col_uniq
        
        for col_uniq in sp_col_unique:
            sr_t = sub[sub[sp_col]==col_uniq][act_col] # serise,             sr_t는 1개의 열
            sr_wf = sub[sub[sp_col]==col_uniq]['WaferNo'] # serise
            if len(sr_wf.unique())==1 :
                wf = sr_wf.to_list()[0]
            else : 
                wf = 'multi'
            print(sp_col_unique, len(sr_wf.unique()))
        
            # 예시 규격 폭 (항목별 실제 스펙/허용오차로 변경 필요)
            target = col_uniq 
            tol = abs(target) * diff
            usl = target + tol
            lsl = target - tol
            
            sr_mean=int(sr_t.mean())                                    # sr_t는 1개의 열
            sr_std=float(f'{sr_t.std(ddof=1):.4f}')
            sr_count=int(sr_t.count())
            
            #--------- 이 부분 추가 cpk → cp, cpk, k ---------------------------  
            #↓       ↓      
            cp, k, cpk = calc_cpk(sr_mean, sr_std, sr_count, usl, lsl)
            
            results.append({
            # "setpoint_tag": sp_col,
            "actual_tag": act_col,
            "target_ref": int(target),
            "WaferNo": wf,
            "lsl": int(lsl),
            "usl": int(usl),
            "mean": sr_mean,
            "std": sr_std,
            "count": sr_count,
            "cp": float(f'{cp:.2f}'),       # 추가
            "k": k,                         # 추가
            "cpk": float(f'{cpk:.2f}'),
            })
            # -----------------------------------------------------------------

    df_cpk = pd.DataFrame(results)
    df_cpk = df_cpk.sort_values(by="cpk", ascending=False)
    print(df_cpk)
    return df_cpk

# %% 7. OLS
def OLS_pro(df_recipe, target) : 
    # from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()                           # 독립변수 x를 정규화
    
    # 1. 실제값 vs 예측값 산점도
    y = df_recipe[target] # 실제값
    X = df_recipe.drop(['WaferNo', target], axis=1)
    
    #                       ----X 데이터 정규화----
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns = X.columns, index = X.index)
    # df_wafer_setpoint.info() 
    
    # 상수항을 추가하는 이유 r2의 왜곡을 방지 (회귀선의 y절편 상수)
    # import statsmodels.api as sm
    X_final = sm.add_constant(X_scaled)
    
    # 3. OLS 모델 학습
    model = sm.OLS(y, X_final)
    results = model.fit()
    r2 = results.rsquared
    y_pred = results.fittedvalues # 예측값 y_pred
    # y = df_recipe[target] ← 실제값 y
    
    print(results, type(results))
    
    dic_X = {}
    dic_X['WaferNo']=df_recipe['WaferNo'].to_list()
    for col in X.columns:
        dic_X[col]=X[col].to_list()
    df_X=pd.DataFrame(dic_X)
    df_result = pd.DataFrame({
        'Actual_y': y,
        'Predicted_y': results.fittedvalues,
        'diff': (y-results.fittedvalues)/y*100
    })
    
    df_result = pd.concat([df_result, df_X], axis=1)
    df_final = df_result.drop_duplicates()
    df_result=df_final.sort_values(by='Actual_y')
    
    # from statsmodels.stats.outliers_influence import variance_inflation_factor
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_final.columns
    vif_data["VIF"] = [variance_inflation_factor(X_final, i) for i in range(len(X_final.columns))]
    
    print(vif_data.sort_values(by="VIF", ascending=False))
    
    # coef_df = results.params.drop('const').sort_values()
    # statsmodels 결과를 데이터프레임으로 변환
    coeff_df = pd.DataFrame({
        "Coefficient": results.params,  # 회귀계수 - 다른 변수가 고정되어 있을 때,
        "Std. Error": results.bse,       # 표준오차 - 추정된 회귀계수(Coefficient) 자체
        "t-value": results.tvalues,     # t 통계량 - 회귀계수가 0과 얼마나 떨어져 있는지
        "p-value": results.pvalues      # 0.05 미만이면 통계적으로 유의미한 영향
    })
    
    # p-value 과학적 표기법 적용
    # coeff_df["p-value"] = coeff_df["p-value"].map(lambda x: f"{x:.2E}")     
    
    return results.summary(), df_result, coeff_df, r2

# %%
# ==============================================================================
# [추가 1] 웨이퍼 49개 측정 좌표 및 두께값 시각화 함수
# ==============================================================================
def wafer_coord_pro(df_waf, wafer='Run#1'):
    fig, ax = plt.subplots(figsize=(8, 6.5))

    # 49개 측정 좌표에 해당하는 두께 값을 색상으로 매핑하여 산점도 출력
    sc = ax.scatter(
        df_waf['x'],
        df_waf['y'],
        c=df_waf[wafer],
        cmap='coolwarm',
        s=380,
        zorder=3
    )

    # 각 원 중앙에 site 번호(1 ~ 49) 텍스트 표기
    for _, row in df_waf.iterrows():
        ax.text(
            row['x'],
            row['y'],
            str(int(row['site'])),
            ha='center',
            va='center',
            fontsize=10,
            color='black',
            zorder=4
        )

    ax.set_title("Wafer Measurement Locations and Values", fontsize=15)
    ax.set_xlabel("X", fontsize=12)
    ax.set_ylabel("Y", fontsize=12)
    ax.set_xlim(-165, 165)
    ax.set_ylim(-165, 165)
    ax.grid(True, zorder=0)
    ax.set_aspect('equal')
    ax.tick_params(labelsize=10)

    # 우측 컬러바 추가
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(f"{wafer} colorbar", fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    plt.tight_layout()
    return fig
# ==============================================================================


# %%
# ==============================================================================
# [추가 2] 웨이퍼 Heatmap 생성 함수 (단일/다중 선택 및 y축(컬러범위) 고정 옵션 지원)
# ==============================================================================
def wafer_heatmap_pro(df_waf, selected_wafers=None, fix_scale=True):
    all_wafers = df_waf.columns[3:].tolist()
    
    # 선택된 웨이퍼가 없으면 전체 웨이퍼를 대상으로 설정
    if not selected_wafers:
        selected_wafers = all_wafers

    x = df_waf['x'].values
    y = df_waf['y'].values

    # 300mm 웨이퍼(반지름 150mm) 격자 생성 및 원형 마스크 설정
    radius = 150
    xi = np.linspace(-radius, radius, 200)
    yi = np.linspace(-radius, radius, 200)
    Xi, Yi = np.meshgrid(xi, yi)
    mask = (Xi**2 + Yi**2) > radius**2

    # 전체 웨이퍼 기준 최소/최대 두께 범위 계산 (fix_scale=True일 때 사용)
    vmin = int(np.floor(df_waf[all_wafers].min().min() / 100.0) * 100)
    vmax = int(np.ceil(df_waf[all_wafers].max().max() / 100.0) * 100)

    # 선택 개수에 따른 서브플롯 행/열 동적 배치 (최대 5열)
    n_wafers = len(selected_wafers)
    if n_wafers == 1:
        nrows, ncols = 1, 1
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.5, 5.5))
        axes_flat = [axes]
    else:
        ncols = min(5, n_wafers)
        nrows = math.ceil(n_wafers / ncols)
        extra_h = 1.0 if fix_scale else 0.0
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.6 * nrows + extra_h))
        axes_flat = np.array(axes).flatten()

    if vmax <= vmin:
        vmax = vmin + 100
    # 공통 등고선 경계와 Normalize로 모든 웨이퍼의 색상 기준 일치
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    norm = Normalize(vmin=vmin, vmax=vmax)
    common_levels = np.linspace(vmin, vmax, 101)
    cf = None
    for idx, wafer in enumerate(selected_wafers):
        ax = axes_flat[idx]
        z = df_waf[wafer].values

        # 49개 측정 포인트를 2D 평면으로 보간 (가장자리 빈틈은 nearest로 보완)
        Zi = griddata((x, y), z, (Xi, Yi), method='cubic')
        Zi_near = griddata((x, y), z, (Xi, Yi), method='nearest')
        Zi = np.where(np.isnan(Zi), Zi_near, Zi)
        Zi[mask] = np.nan

        if fix_scale:
            # [모드 1: True] 전체 웨이퍼 동일 컬러 스케일 적용 (2번째 사진 스타일)
            cf = ax.contourf(Xi, Yi, Zi, levels=common_levels, cmap='coolwarm', norm=norm, extend='both')
            wafer_edge = plt.Circle((0, 0), radius, color='gray', fill=False, linewidth=1.0)
            ax.add_patch(wafer_edge)
            ax.set_title(f"{wafer}:{int(round(z.mean()))}", fontsize=10)
            ax.set_xlim(-155, 155)
            ax.set_ylim(-155, 155)
        else:
            # [모드 2: False] 웨이퍼별 개별 스케일 + 등고선/격자 적용 (3번째 사진 스타일)
            cf = ax.contourf(Xi, Yi, Zi, levels=15, cmap='RdYlBu_r')
            ax.contour(Xi, Yi, Zi, levels=15, colors='black', linewidths=0.4, alpha=0.5)
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.set_title(f"{wafer} Wafer Thickness (PECVD)", fontsize=12, fontweight='bold')
            ax.set_xlabel("X Position (mm)", fontsize=12)
            ax.set_ylabel("Y Position (mm)", fontsize=10)
            ax.set_xlim(-160, 160)
            ax.set_ylim(-160, 160)

        # 원본 좌표 표시 방식 복원: 두 모드 모두 mm 단위와 동일 눈금
        ax.set_xlabel("X Position (mm)", fontsize=10, labelpad=4)
        ax.set_ylabel("Y Position (mm)", fontsize=10, labelpad=4)
        ax.set_xticks(np.arange(-150, 151, 50))
        ax.set_yticks(np.arange(-150, 151, 50))
        ax.set_xlim(-165, 165)
        ax.set_ylim(-165, 165)
        ax.tick_params(labelsize=9)
        ax.set_aspect('equal')

    # 남는 빈 서브플롯 숨김 처리
    for idx in range(n_wafers, len(axes_flat)):
        axes_flat[idx].axis('off')

    if fix_scale and cf is not None:
        fig.tight_layout(rect=[0.015, 0.015, 0.985, 1 - 1.05 / fig.get_figheight()], pad=1.6, w_pad=2.0, h_pad=2.4)
        cbar_ax = fig.add_axes([0.25, 1 - 0.65 / fig.get_figheight(), 0.5, 0.16 / fig.get_figheight()])
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap='coolwarm'), cax=cbar_ax, orientation='horizontal', ticks=np.linspace(vmin, vmax, 6))
        cbar.ax.xaxis.set_ticks_position('top')
        cbar.ax.xaxis.set_label_position('top')
        cbar.set_label(f"Thickness (Å) (Range: {vmin} - {vmax})", fontsize=12, labelpad=6)
        cbar.ax.tick_params(labelsize=10)
    else:
        fig.tight_layout(pad=1.6, w_pad=2.0, h_pad=2.4)

    return fig
# ==============================================================================

# [추가] 6. 레시피 상관계수
# %% Recipe 상관관계 분석

def correlation_pro(df_recipe, mode='recipe',
                    method='pearson'):

    # Recipe / Actual 선택
    prefix = 'rep_' if mode == 'recipe' else 'flow_'

    cols = [
        c for c in df_recipe.columns
        if c.startswith(prefix)
    ]

    targets = [
        'waf_mean',
        'waf_uniformity'
    ]

    # Wafer 단위 평균 집계
    df_corr = (
        df_recipe
        .groupby('WaferNo')[cols + targets]
        .mean()
        .reset_index()
    )

    # 상관계수 계산
    corr_matrix = df_corr[cols + targets].corr(
        method=method
    )

    # 상관계수 및 p-value 계산
    results = []

    for target in targets:
        for col in cols:

            sub = df_corr[[col, target]].dropna()

            if len(sub) < 2 or sub[col].nunique() < 2 or sub[target].nunique() < 2:
                r, p = float('nan'), float('nan')
            elif method == 'pearson':
                r, p = stats.pearsonr(
                    sub[col], sub[target]
                )
            else:
                r, p = stats.spearmanr(
                    sub[col], sub[target]
                )

            results.append({
                'Parameter': col,
                'Target': target,
                'Correlation': r,
                'Abs_Correlation': abs(r),
                'p-value': p,
                'R2': r**2 if method == 'pearson'
                      else float('nan'),
                'Count': len(sub),
                'Significant': p < 0.05
            })

    df_rank = pd.DataFrame(results)

    df_rank = df_rank.sort_values(
        by='Abs_Correlation',
        ascending=False
    )

    return df_corr, corr_matrix, df_rank


# %% 8. 시계열 자료 (실제 datetime 기반)
TS_PARAMS = ['Si2H6', 'N2O', 'TN2', 'Pressure', 'Power', 'Temp']
# 원본 헤더에 단위가 명시되지 않아 일반적인 PECVD 단위를 가정함.
TS_UNITS = dict(zip(TS_PARAMS, ['sccm', 'sccm', 'sccm', 'mTorr', 'W', '°C']))
TS_COLORS = dict(zip(TS_PARAMS, ['#2563eb', '#f59e0b', '#16a34a', '#dc2626', '#9333ea', '#0891b2']))


def timeseries_data(df_pecvd, df_recipe):
    # 기존 분석용 데이터프레임을 변경하지 않고 시간 정보만 결합
    if not df_pecvd.index.is_unique or not df_recipe.index.is_unique:
        raise ValueError('시간 정보 연결에 필요한 인덱스가 중복되었습니다.')
    if not df_recipe.index.isin(df_pecvd.index).all():
        raise ValueError('설비 데이터와 레시피 데이터의 인덱스가 일치하지 않습니다.')
    df = df_recipe.copy()
    df['datetime'] = pd.to_datetime(df_pecvd['datetime'].reindex(df.index), errors='coerce')
    if df['datetime'].isna().any():
        raise ValueError('유효하지 않은 datetime이 있습니다.')
    df = df.dropna(subset=['WaferNo']).sort_values('datetime', kind='stable')
    df['Run'] = 'Run#' + df['WaferNo'].astype(str)
    df['Elapsed'] = (df['datetime'] - df.groupby('Run')['datetime'].transform('min')).dt.total_seconds()
    return df


def timeseries_wafer_list(df):
    return df.sort_values('datetime', kind='stable')['Run'].unique().tolist()


def ts_limits(values):
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return None
    lo, hi = arr.min(), arr.max()
    pad = (hi-lo)*0.08 if hi != lo else max(abs(lo)*0.01, 0.01)
    return lo-pad, hi+pad


def ts_plain_ticks(ax, xaxis=True):
    # 과학적 표기 및 offset 제거: 2000, 3000 형식, 필요한 소수는 유지
    from matplotlib.ticker import ScalarFormatter
    for axis in ([ax.xaxis, ax.yaxis] if xaxis else [ax.yaxis]):
        fmt = ScalarFormatter(useOffset=False)
        fmt.set_scientific(False)
        axis.set_major_formatter(fmt)


def timeseries_pro(df, mode, params=None, runs=None, display='individual', fixed=True, scale_runs=None):
    params = TS_PARAMS if params is None else params
    runs = timeseries_wafer_list(df) if runs is None else runs
    if not params or not runs:
        raise ValueError('공정 인자와 웨이퍼를 선택하세요.')
    scale_df = df[df['Run'].isin(scale_runs if scale_runs is not None else runs)]
    df = df[df['Run'].isin(runs)].copy()
    runs = timeseries_wafer_list(df)
    groups = {r: df[df['Run']==r] for r in runs}
    # 전체 Run의 측정값을 실제 공정 순서대로 연결 (평균화하지 않음)
    if mode == 'all_runs':
        ncols = min(2, len(params))
        nrows = math.ceil(len(params) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(7*ncols, 3.5*nrows),
                                 squeeze=False, layout='constrained')
        starts, centers, labels = [], [], []
        offset = 0
        xs = []
        for r in runs:
            sub = groups[r].sort_values('datetime', kind='stable')
            x = np.arange(offset, offset + len(sub))
            xs.append(x)
            starts.append(offset)
            centers.append((x[0]+x[-1])/2)
            labels.append(r)
            offset += len(sub)
        ordered = pd.concat([groups[r].sort_values('datetime', kind='stable') for r in runs])
        x = np.concatenate(xs)
        for ax, p in zip(axes.flat, params):
            ax.plot(x, ordered['rep_'+p], color='#2563eb', linewidth=1.6, label='Setpoint')
            ax.plot(x, ordered['flow_'+p], color='#ff7f0e', alpha=.75, linewidth=1.3, label='Actual')
            ax.set_title(p)
            ax.set_ylabel(f'{p} ({TS_UNITS[p]})')
            ax.set_xticks(centers, labels, rotation=55, ha='right')
            ax.set_xlabel('Run No.')
            ax.set_xlim(-1, offset)
            ax.grid(axis='y', alpha=.2)
            ts_plain_ticks(ax, xaxis=False)
        for ax in list(axes.flat)[len(params):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.set_layout_engine(None)
        fig.tight_layout(rect=[0, 0, 1, .90])
        fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(.5, .965))
        fig.suptitle('Setpoint vs Actual', fontsize=15, y=.995)
        return fig, None

    prefix = 'rep_' if mode=='setpoint' else 'flow_'
    compare = mode == 'detail'
    if compare: display = 'individual'
    individual = display=='individual'
    k = len(params) if individual else 1
    ncols = min(len(runs), 3 if k==1 else 2)
    # 상세 분석은 한 Run의 인자들을 3열로 배치
    detail = mode=='detail'
    if detail:
        ncols = min(3,len(params)); nrows = math.ceil(len(params)/ncols)
    else:
        nrows = math.ceil(len(runs)/ncols)*k
    # [수정] 전체 18개 Run을 3열 x 6행의 한 그림으로 표시
    compact = not detail and k == 1
    if compact:
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.1*ncols, 1.75*nrows+0.65),
                                 squeeze=False, sharex=True, layout='constrained')
    else:
        fig, axes = plt.subplots(nrows,ncols,figsize=(5.1*ncols,2.55*nrows+0.5),squeeze=False,layout='constrained')
    global_x = max(scale_df.Elapsed.max(),1)
    limits = {}
    for p in params:
        vals = pd.concat([scale_df['rep_'+p],scale_df['flow_'+p]]) if compare else scale_df[prefix+p]
        limits[p] = ts_limits(vals)
    shared = ts_limits(scale_df[[prefix+p for p in params]].to_numpy())
    # [수정 v9] 같은 축 범위에는 동일한 눈금 위치를 적용
    from matplotlib.ticker import MaxNLocator
    def common_ticks(bounds):
        if bounds is None:
            return None
        lo, hi = bounds
        ticks = MaxNLocator(nbins=4).tick_values(lo, hi)
        return ticks[(ticks >= lo) & (ticks <= hi)]

    fixed_ticks = {p: common_ticks(limits[p]) for p in params}
    shared_ticks = common_ticks(shared)
    time_ticks = np.arange(0, global_x + 1e-9, 5)
    if len(time_ticks) < 2:
        time_ticks = np.linspace(0, global_x, 3)
    used=set()
    for i,r in enumerate(runs):
        sub=groups[r]
        for j in range(k):
            row,col = (j//ncols,j%ncols) if detail else ((i//ncols)*k+j,i%ncols)
            ax=axes[row,col]; used.add((row,col))
            ps=[params[j]] if individual else params
            for p in ps:
                if compare:
                    ax.plot(sub.Elapsed,sub['rep_'+p],'--',color='#dc2626',label='Setpoint',linewidth=1.5)
                    ax.plot(sub.Elapsed,sub['flow_'+p],color='#2563eb',label='Actual',linewidth=1.5)
                else:
                    y=sub[prefix+p]
                    ax.plot(sub.Elapsed,y,color=TS_COLORS[p],label=p,linewidth=1.4)
            if individual:
                p=ps[0]; ax.set_title(r if compact else f'{r} | {p}'); ax.set_ylabel(TS_UNITS[p] if compact else f'{p} ({TS_UNITS[p]})')
                if fixed and limits[p]: ax.set_ylim(*limits[p])
            else:
                ax.set_title(r); ax.set_ylabel('Value (mixed units)')
                if fixed and shared: ax.set_ylim(*shared)
            ax.set_xlim(0,global_x); ax.grid(alpha=.2)
            if compact:
                from matplotlib.ticker import MaxNLocator
                ax.set_title(r, fontsize=12, fontweight='bold')
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                ax.tick_params(axis='both', labelsize=10)
                ax.tick_params(axis='x', labelbottom=True)
                ax.set_xlabel('Time (s)' if i+ncols >= len(runs) else '')
            else:
                ax.set_xlabel('Time (s)')
            # set_yticks 이후 ylim 재설정: 축 범위가 자동 확장되지 않도록 함
            if fixed:
                bounds = limits[ps[0]] if individual else shared
                ticks = fixed_ticks[ps[0]] if individual else shared_ticks
                if bounds is not None and ticks is not None:
                    ax.set_yticks(ticks)
                    ax.set_ylim(*bounds)
            ax.set_xticks(time_ticks)
            ax.set_xlim(0, global_x)
            ts_plain_ticks(ax)
    for row in range(nrows):
        for col in range(ncols):
            if (row,col) not in used: axes[row,col].set_visible(False)
    if not individual:
        # 중첩 그래프도 범례는 그림 위에 한 번만 표시
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.set_layout_engine(None)
        fig.tight_layout(rect=[0, 0, 1, .94])
        fig.legend(handles, labels, loc='upper center', ncol=min(6, len(params)), bbox_to_anchor=(.5, .995))
    if detail:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.set_layout_engine(None)
        fig.tight_layout(rect=[0, 0, 1, .91])
        fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(.5, .99))
    return fig, None


# ==============================================================================
# [추가 3] 9. 다중회귀분석 기반 최적 레시피 도출 및 시각화 함수 (Prerun1 제외)
# ==============================================================================
def optimal_recipe_pro(
    df_waf,
    df_recipe,
    target_thk=3300.0,
    area_mode="total",        # "total": 49-point 전체 / "cmean": EE 제외 25-point
    pressure_mode="fixed",    # "fixed": 2250 mTorr 고정 / "free": 2250 ~ 2700 mTorr 자유
    use_bounds=True,
):
    from scipy.optimize import minimize

    # 1. Run#1 ~ Run#18 단위 데이터 집계 (Prerun1 제외)
    df_sub = df_recipe[df_recipe["WaferNo"].astype(str) != "Prerun1"].copy()
    df_sub["Run_num"] = df_sub["WaferNo"].astype(int)
    df_run = (
        df_sub.sort_values("Run_num")
        .groupby("Run_num", as_index=False)
        .first()
    )

    # 2. 계측 영역(49-point 전체 vs EE 제외 25-point cmean)에 따른 두께/균일도 계산
    thk_list, unif_list = [], []
    for rno in df_run["Run_num"]:
        col = f"Run#{rno}"
        sr = pd.to_numeric(df_waf[col], errors="coerce").dropna()
        if area_mode == "cmean":
            sr = sr.iloc[:25]  # Edge 제외 Center + Near center 25개 포인트
        thk_list.append(float(sr.mean()))
        unif_list.append(float((sr.max() - sr.min()) / (sr.max() + sr.min()) * 100.0))

    df_run["target_thk_val"] = thk_list
    df_run["target_unif_val"] = unif_list

    rep_cols = ["rep_Si2H6", "rep_N2O", "rep_TN2", "rep_Pressure", "rep_Power", "rep_Temp"]
    labels = ["Si2H6 (sccm)", "N2O (sccm)", "N2 (sccm)", "Pressure (mTorr)", "Power (W)", "Temp (°C)"]
    baseline = np.array([200.0, 4000.0, 3000.0, 2250.0, 400.0, 360.0])

    # 3. 다중선형회귀모델 학습 (비표준화 + 표준화 회귀계수 동시 산출)
    X_raw = df_run[rep_cols].astype(float)
    X = sm.add_constant(X_raw)
    model_thk = sm.OLS(df_run["target_thk_val"], X).fit()
    model_unif = sm.OLS(df_run["target_unif_val"], X).fit()

    scaler = StandardScaler()
    X_std = sm.add_constant(pd.DataFrame(scaler.fit_transform(X_raw), columns=rep_cols, index=X_raw.index))
    model_thk_std = sm.OLS(df_run["target_thk_val"], X_std).fit()
    model_unif_std = sm.OLS(df_run["target_unif_val"], X_std).fit()

    # 상세 회귀분석 통계표 구성
    coef_df = pd.DataFrame({
        "Parameter": ["const"] + labels,
        "THK_Coef": model_thk.params.values,
        "THK_Std_Beta": [np.nan] + model_thk_std.params.values[1:].tolist(),
        "THK_Std_Err": model_thk.bse.values,
        "THK_t": model_thk.tvalues.values,
        "THK_p_value": model_thk.pvalues.values,
        "THK_Sig": ["-" if i == 0 else ("유의 (p<0.05)" if p < 0.05 else "비유의")
                    for i, p in enumerate(model_thk.pvalues.values)],
        "Unif_Coef": model_unif.params.values,
        "Unif_Std_Beta": [np.nan] + model_unif_std.params.values[1:].tolist(),
        "Unif_Std_Err": model_unif.bse.values,
        "Unif_t": model_unif.tvalues.values,
        "Unif_p_value": model_unif.pvalues.values,
        "Unif_Sig": ["-" if i == 0 else ("유의 (p<0.05)" if p < 0.05 else "비유의")
                     for i, p in enumerate(model_unif.pvalues.values)] })



    # ==========================================================================
    # [수정 2] Power(W)의 실험 최소/최대 및 탐색 제약 범위를 360 ~ 440으로 명시 지정
    # ==========================================================================
    exp_mins, exp_maxs = [], []
    bounds = []
    bound_desc = []
    for i, col in enumerate(rep_cols):
        if col == "rep_Power":
            exp_min, exp_max = 360.0, 440.0
        else:
            exp_min = float(df_run[col].min())
            exp_max = float(df_run[col].max())

        exp_mins.append(exp_min)
        exp_maxs.append(exp_max)

        if col == "rep_Pressure":
            if pressure_mode == "fixed":
                bounds.append((2250.0, 2250.0))
                bound_desc.append("2250 (고정)")
            else:
                upper_p = 2700.0 if use_bounds else None
                bounds.append((exp_min, upper_p))
                bound_desc.append(f"{exp_min:.0f} ~ 2700")
        else:
            if use_bounds:
                bounds.append((exp_min, exp_max))
                bound_desc.append(f"{exp_min:.0f} ~ {exp_max:.0f}")
            else:
                bounds.append((0.0, None))
                bound_desc.append("제한 없음")
    # ==========================================================================


    # 5. 제약조건부 최적화 (평균 두께 == target_thk 만족 + Uniformity 최소화)
    scales = np.array([20.0, 400.0, 300.0, 250.0, 40.0, 40.0])

    def objective(x):
        pred_u = model_unif.predict([1.0, *x])[0]
        # 동일 균일도 해가 존재할 경우 기존 BKM 기준값에서 불필요한 이탈을 방지하는 미세 정규화 항
        reg = 1e-4 * np.sum(((x - baseline) / scales) ** 2)
        return pred_u + reg

    res = minimize(
        objective,
        x0=baseline.copy(),
        method="SLSQP",
        bounds=bounds,
        constraints={
            "type": "eq",
            "fun": lambda x: model_thk.predict([1.0, *x])[0] - target_thk,
        },
        options={"maxiter": 500, "ftol": 1e-10},
    )

    opt_x = res.x
    pred_thk = float(model_thk.predict([1.0, *opt_x])[0])
    pred_unif = float(model_unif.predict([1.0, *opt_x])[0])
    base_thk = float(model_thk.predict([1.0, *baseline])[0])
    base_unif = float(model_unif.predict([1.0, *baseline])[0])

    df_opt = pd.DataFrame({
        "공정 인자": labels,
        "실험 최소값": exp_mins,
        "실험 최대값": exp_maxs,
        "탐색 제약 범위": bound_desc,
        "기존 기준(BKM)": baseline,
        "도출 최적 레시피": np.round(opt_x, 2),
        "변화량 (Δ)": np.round(opt_x - baseline, 2),
    })

    df_run["pred_thk_val"] = model_thk.fittedvalues
    df_run["pred_unif_val"] = model_unif.fittedvalues

    metrics = {
        "success": bool(res.success),
        "r2_thk": float(model_thk.rsquared),
        "adj_r2_thk": float(model_thk.rsquared_adj),
        "f_p_thk": float(model_thk.f_pvalue),
        "r2_unif": float(model_unif.rsquared),
        "adj_r2_unif": float(model_unif.rsquared_adj),
        "f_p_unif": float(model_unif.f_pvalue),
        "pred_thk": pred_thk,
        "pred_unif": pred_unif,
        "base_thk": base_thk,
        "base_unif": base_unif,
        "opt_x": opt_x,
        "baseline": baseline,
        "labels": labels,
    }

    return df_opt, coef_df, df_run, metrics


def optimal_recipe_plot(df_opt, coef_df, df_run, metrics, target_thk=3300.0):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1) 두께 회귀모델 표준화 계수 (영향력 크기 및 유의성)
    ax1 = axes[0, 0]
    sub_coef = coef_df.iloc[1:].copy()
    y_pos = np.arange(len(sub_coef))
    colors_thk = ["#d9534f" if p < 0.05 else "#94a3b8" for p in sub_coef["THK_p_value"]]
    bars1 = ax1.barh(y_pos, sub_coef["THK_Std_Beta"], color=colors_thk, height=0.55)
    ax1.axvline(0, color="black", linewidth=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sub_coef["Parameter"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Standardized Beta (표준화 계수)")
    ax1.set_title(f"1) 두께 모델 표준화 계수 (R²={metrics['r2_thk']:.3f}, 빨강: p<0.05)", loc="left")
    ax1.grid(axis="x", alpha=0.25)
    for bar, beta, pval in zip(bars1, sub_coef["THK_Std_Beta"], sub_coef["THK_p_value"]):
        offset = 3 if beta >= 0 else -3
        ha = "left" if beta >= 0 else "right"
        ax1.text(beta + offset, bar.get_y() + bar.get_height() / 2,
                 f"{beta:+.1f} (p={pval:.3f})", va="center", ha=ha, fontsize=9)
    xlim1 = ax1.get_xlim()
    ax1.set_xlim(xlim1[0] - 28, xlim1[1] + 35)

    # 2) 균일도 회귀모델 표준화 계수 (음수일수록 균일도 개선)
    ax2 = axes[0, 1]
    colors_unif = ["#2563eb" if p < 0.05 else "#94a3b8" for p in sub_coef["Unif_p_value"]]
    bars2 = ax2.barh(y_pos, sub_coef["Unif_Std_Beta"], color=colors_unif, height=0.55)
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sub_coef["Parameter"])
    ax2.invert_yaxis()
    ax2.set_xlabel("Standardized Beta (음수 = 균일도 개선)")
    ax2.set_title(f"2) 균일도 모델 표준화 계수 (R²={metrics['r2_unif']:.3f}, 파랑: p<0.05)", loc="left")
    ax2.grid(axis="x", alpha=0.25)
    for bar, beta, pval in zip(bars2, sub_coef["Unif_Std_Beta"], sub_coef["Unif_p_value"]):
        offset = 0.008 if beta >= 0 else -0.008
        ha = "left" if beta >= 0 else "right"
        ax2.text(beta + offset, bar.get_y() + bar.get_height() / 2,
                 f"{beta:+.3f} (p={pval:.3f})", va="center", ha=ha, fontsize=9)
    xlim2 = ax2.get_xlim()
    ax2.set_xlim(xlim2[0] - 0.09, xlim2[1] + 0.09)

    # 3) 두께 회귀모델 Actual vs Predicted 및 Target 위치
    ax3 = axes[1, 0]
    actual = df_run["target_thk_val"]
    pred = df_run["pred_thk_val"]
    ax3.scatter(actual, pred, color="#3b82f6", edgecolor="black", s=65, alpha=0.85, label="Run#1~18 실측 vs 예측")
    lo = min(actual.min(), pred.min(), target_thk) - 30
    hi = max(actual.max(), pred.max(), target_thk) + 30
    ax3.plot([lo, hi], [lo, hi], color="#dc2626", linestyle="--", linewidth=1.5, label="Ideal (y = x)")
    ax3.scatter([target_thk], [metrics["pred_thk"]], color="#f59e0b", edgecolor="black",
                marker="*", s=240, zorder=5, label=f"최적 레시피 ({metrics['pred_thk']:.1f} Å)")
    ax3.set_xlim(lo, hi)
    ax3.set_ylim(lo, hi)
    ax3.set_xlabel("Actual Thickness (Å)")
    ax3.set_ylabel("Predicted Thickness (Å)")
    ax3.set_title("3) 두께 예측 적합도 (Actual vs Predicted)", loc="left")
    ax3.grid(True, alpha=0.25)
    ax3.legend(loc="upper left", frameon=True)

    # 4) 실험 범위(Min~Max) 내 기존 BKM vs 도출 최적 레시피 위치 비교 (%)
    ax4 = axes[1, 1]
    mins = df_opt["실험 최소값"].to_numpy(dtype=float)
    maxs = df_opt["실험 최대값"].to_numpy(dtype=float)
    spans = np.where(maxs > mins, maxs - mins, 1.0)
    bkm_pct = (metrics["baseline"] - mins) / spans * 100.0
    opt_pct = (metrics["opt_x"] - mins) / spans * 100.0

    ax4.barh(y_pos, [100] * len(y_pos), color="#e2e8f0", height=0.45, label="실험 탐색 범위 (0~100%)")
    ax4.scatter(bkm_pct, y_pos, color="#475569", s=80, zorder=4, label="기존 기준(BKM)")
    ax4.scatter(opt_pct, y_pos, color="#dc2626", marker="D", s=85, zorder=5, label="도출 최적 레시피")
    for i, (bp, op, ov) in enumerate(zip(bkm_pct, opt_pct, metrics["opt_x"])):
        ax4.plot([bp, op], [i, i], color="#dc2626", linewidth=1.8, zorder=3)
        ax4.text(min(op + 3, 98), i - 0.25, f"{ov:.1f}", color="#b91c1c", fontsize=9, fontweight="bold")
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(metrics["labels"])
    ax4.invert_yaxis()
    ax4.set_xlim(-5, 112)
    ax4.set_xlabel("실험 범위 내 상대 위치 (0% = 실험 최소값, 100% = 실험 최대값)")
    ax4.set_title("4) 실험 범위 내 최적 레시피 파라미터 위치", loc="left")
    ax4.grid(axis="x", alpha=0.25)
    ax4.legend(loc="lower right", frameon=True)

    fig.tight_layout(pad=2.0)
    return fig
# ==============================================================================