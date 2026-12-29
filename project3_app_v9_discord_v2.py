# -*- coding: utf-8 -*-
"""Streamlit UI for PJ3 with Discord Interlock Alarm. Run: python -m streamlit run project3_app_v9_discord_v2.py"""
from pathlib import Path
import streamlit as st

# Spyder Run / External Terminal: 현재 인터프리터로 Streamlit 서버 시작.
# Streamlit 서버가 이 파일을 다시 실행할 때는 아래 UI만 실행하여 중복 시작 방지.
if not st.runtime.exists():
    if __name__ == '__main__':
        import sys
        import subprocess
        app_path = Path(__file__).resolve()
        command = [sys.executable, '-m', 'streamlit', 'run', str(app_path),
                   '--server.headless=false']
        print('Streamlit 시작 중... 브라우저가 열릴 때까지 기다려 주세요.')
        try:
            result = subprocess.run(command, cwd=str(app_path.parent), check=False)
            if result.returncode:
                print(f'Streamlit 종료 코드: {result.returncode}')
        except KeyboardInterrupt:
            print('Streamlit 실행을 종료했습니다.')
else:
    from io import BytesIO
    import hashlib
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from project3_service_v9_discord_v2 import (load_csv, split_lots, label_splits, feature_audit,
                                             train_models, FEATURES, CATEGORICAL, TARGETS, predict_one,
                                             process_stats, capability, reverse_spec, find_csv_path,
                                             eda_numeric_columns, eda_clean, eda_summary, eda_group_stats,
                                             eda_lot_trend, eda_correlations, eda_label_compare,
                                             send_discord_alarm, suggest_adjustments, format_limit_str)

    st.set_page_config(page_title='PJ3 | PECVD FDC · VM', layout='wide')
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                         'font.size':10,'axes.labelsize':10,'figure.dpi':120})
    st.title('PECVD 공정 데이터 분석')
    st.caption('Project 3 · v9 | FDC 양·불량 예측 · VM 가상계측')
    pages=['① 데이터 전처리','② EDA 분석','③ Spec 및 Labeling',
           '④ Feature 선정','⑤ 분류 모델 (FDC)','⑥ 회귀 모델 (VM)','⑦ 예측 실습']
    st.markdown('''<style>
        .block-container {max-width:1100px; padding-top:2.4rem; padding-bottom:3rem;}
        [data-testid="stMetric"] {border:1px solid rgba(128,128,128,.22);
           border-radius:10px; padding:12px 14px;}
        [data-testid="stSidebar"] hr {margin: .7rem 0;}
        </style>''', unsafe_allow_html=True)

    @st.cache_data(show_spinner=False)
    def prepare(data, sigma, mode, spec_tuple, goal, method):
        df=load_csv(BytesIO(data))
        specs={'Depo_THK':(spec_tuple[0],spec_tuple[1]),'Particle':(None,spec_tuple[2])}
        parts,limits=label_splits(split_lots(df,method),sigma,mode,specs,goal)
        return df,parts,limits

    @st.cache_resource(show_spinner=False)
    def fit(data, sigma, mode, spec_tuple, goal, task, target, features, balance, method):
        _,parts,_=prepare(data,sigma,mode,spec_tuple,goal,method)
        specs={'Depo_THK':(spec_tuple[0],spec_tuple[1]),'Particle':(None,spec_tuple[2])}
        return train_models(parts,task,target,features,balance,method,sigma,mode,specs,goal)

    # 화면에 존재하지 않는 위젯은 Streamlit에서 삭제될 수 있으므로,
    # 적용한 분석 조건을 별도의 세션 상태에 보관한다.
    if 'pj3_settings' not in st.session_state:
        st.session_state['pj3_settings']={
            'method':'wafer','mode':'sigma','sigma':3.0,'goal':1.33,
            'spec_tuple':(3800.0,4200.0,200.0),'features':list(FEATURES),
            'upload_bytes':None,'upload_name':None,'upload_generation':0}
    settings=st.session_state['pj3_settings']
    DEFAULT_DISCORD_WEBHOOK = 'https://discord.com/api/webhooks/1587309989620613182/o7Nkwf4IFbfNOy5Zui_U7TQydMHnrLgXhbFQU6XHe7osIn6PdWcBqaeLVnMj3TDsehjR'
    with st.sidebar:
        page=st.radio('프로젝트 진행 순서',pages,key='pj3_page')
        st.divider()
        with st.expander('🚨 Discord Interlock 설정', expanded=False):
            discord_url = st.text_input(
                '웹후크 URL',
                value=st.session_state.get('pj3_discord_url', DEFAULT_DISCORD_WEBHOOK),
                type='password',
                key='pj3_discord_url',
                help='공개 저장소 공유 시 웹후크 URL을 재발급하거나 환경변수로 분리하세요.'
            )
            auto_discord = st.checkbox(
                '⑦ 예측 실습 불량 시 자동 발송',
                value=True,
                key='pj3_auto_discord'
            )
    previous_page=st.session_state.get('pj3_previous_page')
    st.session_state['pj3_previous_page']=page

    # 해당 메뉴에서만 설정 위젯을 표시한다. 다른 메뉴는 저장된 조건을 사용한다.
    if page=='① 데이터 전처리':
        st.header('데이터 전처리')
        st.write('원본 데이터를 확인하고 모델 학습에 필요한 정답을 생성합니다.')
        st.subheader('데이터 불러오기')
        if settings['upload_bytes'] is not None:
            st.caption(f"현재 업로드 데이터: {settings['upload_name']}")
            if st.button('기본 data 폴더 파일 사용'):
                settings['upload_bytes']=None
                settings['upload_name']=None
                settings['upload_generation']+=1
        file=st.file_uploader('CSV 업로드 (기본 data 폴더 사용 시 생략)',type=['csv'],
                              key=f"pj3_csv_{settings['upload_generation']}")
        if file is not None:
            settings['upload_bytes']=file.getvalue()
            settings['upload_name']=file.name
        st.subheader('데이터 분할 방식 (80:20)')
        settings['method']=st.radio('학습 / 테스트 분할',['wafer','lot'],
                            index=['wafer','lot'].index(settings['method']),
                            format_func=lambda x:'Wafer 무작위 (수업 방식)' if x=='wafer' else 'LOT 시간순 분할',
                            horizontal=True,key='pj3_method_widget')
        if settings['method']=='wafer':
            st.caption('random_state=42 · 같은 LOT가 Train/Test에 포함될 수 있습니다.')
        else:
            st.caption('과거 80% LOT 학습 · 이후 20% LOT 독립 평가.')

    elif page=='③ Spec 및 Labeling':
        st.header('양·불량 기준 설정')
        st.write('선택한 기준을 Train에서 정하고, 동일한 기준으로 양품(0)과 이탈(1)을 표시합니다.')
        st.subheader('라벨링 기준 선택')
        modes=['sigma','manual','cpk']
        selected_mode=st.radio('양·불량 라벨링 기준',modes,index=modes.index(settings['mode']),
                  format_func=lambda x:{'sigma':'통계적 기준 (Sigma)','manual':'사용자 지정 임시 Spec','cpk':'목표 Cpk 역산 (가정)'}[x],
                  horizontal=True,key='pj3_mode_widget')
        if selected_mode=='sigma':
            settings['sigma']=st.slider('통계적 경계 (± kσ)',1.0,4.0,float(settings['sigma']),0.25,
                                       key='pj3_sigma_widget')
            settings['mode']='sigma'
        elif selected_mode=='manual':
            st.caption('교육용 임시 규격이며 실제 제품 규격이 아닙니다.')
            a,b,c=st.columns(3)
            current=settings['spec_tuple']
            lsl=a.number_input('Depo_THK LSL (Å)',value=float(current[0]),key='pj3_lsl_widget')
            usl=b.number_input('Depo_THK USL (Å)',value=float(current[1]),key='pj3_usl_widget')
            pusl=c.number_input('Particle USL',min_value=0.0,value=float(current[2]),key='pj3_pusl_widget')
            if not all(np.isfinite(v) for v in (lsl,usl,pusl)) or lsl>=usl:
                st.warning('LSL은 USL보다 작아야 합니다. 올바르게 입력하기 전까지 이전에 적용한 기준을 유지합니다.')
                st.stop()
            settings['spec_tuple']=(lsl,usl,pusl)
            settings['mode']='manual'
        else:
            settings['goal']=st.number_input('목표 Cpk',min_value=0.1,max_value=5.0,
                                          value=float(settings['goal']),step=0.01,key='pj3_goal_widget')
            settings['mode']='cpk'
            st.caption('Train 평균 및 LOT 내 산포 기반 역산. 실제 제품 규격이 아니며 동일 데이터에서 목표값이 나옵니다.')

    elif page=='④ Feature 선정':
        st.header('Feature 선정')
        st.write('공정 종료 후 POST 계측 전에 사용할 수 있는 변수만 X로 선택합니다.')
        settings['features']=st.multiselect('모델 입력 Feature',FEATURES,default=settings['features'],
                                           key='pj3_features_widget')
        st.caption(f"선택 {len(settings['features'])} / {len(FEATURES)}개 · POST 정보 제외")
        if not settings['features']:
            st.warning('모델 학습을 위해 최소 1개 Feature를 선택하세요.')

    method=settings['method']
    mode=settings['mode']
    sigma=settings['sigma']
    goal=settings['goal']
    spec_tuple=settings['spec_tuple']
    features=list(settings['features'])
    local=find_csv_path()
    try:
        data=settings['upload_bytes'] if settings['upload_bytes'] is not None else (local.read_bytes() if local is not None else None)
    except OSError as e:
        st.error(f'CSV를 읽을 수 없습니다: {e}')
        st.info('① 데이터 전처리에서 다른 CSV를 선택할 수 있습니다.')
        st.stop()
    if data is None:
        st.info('CSV 파일을 프로젝트 data 폴더에 넣거나 ① 데이터 전처리 메뉴에서 업로드하세요.')
        st.stop()
    if page=='① 데이터 전처리':
        data_label = settings['upload_name'] if settings['upload_bytes'] is not None else (local.name if local is not None else '—')
        data_help = f"파일 경로: {local}" if settings['upload_bytes'] is None and local is not None else '직접 업로드한 CSV 파일'
        st.caption(f"사용 데이터: `{data_label}`", help=data_help)
    try:
        df,parts,limits=prepare(data,sigma,mode,spec_tuple,goal,method)
    except Exception as e:
        st.error(str(e))
        st.info('① 데이터 전처리에서 분할 또는 데이터를 확인하고, ③ Spec 및 Labeling에서 기준을 확인하세요.')
        st.stop()
    train,test=parts
    st.caption(f"Train {len(train):,}장 / Test {len(test):,}장 · "
               + ('Wafer 무작위 분할' if method=='wafer' else 'LOT 시간순 분할'))
    if page=='① 데이터 전처리':
        a,b,c,d=st.columns(4)
        a.metric('전체 Wafer',f'{len(df):,}장')
        b.metric('전체 LOT',f'{df.LOT.nunique():,}개')
        c.metric('Train',f'{len(train):,}장')
        d.metric('Test',f'{len(test):,}장')
        st.subheader('파생변수 생성')
        st.code('Depo_THK = POST THK AVG - PRE THK AVG\nParticle = max(POST PC - PRE PC, 0)',language='python')
        preview_df = df[['LOT','WF','PRE THK AVG','POST THK AVG','Depo_THK',
                         'PRE PC','POST PC','Particle']].sample(10, random_state=42).round(2)
        st.dataframe(preview_df, hide_index=True, use_container_width=True)
        neg_cnt = int((df['POST PC'] < df['PRE PC']).sum())
        neg_pct = (neg_cnt / len(df) * 100) if len(df) else 0.0
        st.caption(f'Particle 감소분(POST PC < PRE PC)은 0으로 처리합니다. 전체 데이터 기준 해당 Wafer: {neg_cnt:,}장 ({neg_pct:.2f}%).')
        st.subheader('데이터 품질 확인')
        audit=feature_audit(df)
        a,b,c,d=st.columns(4)
        a.metric('원본 컬럼',len(df.columns)-len(TARGETS))
        b.metric('사용 컬럼',len(FEATURES))
        c.metric('결측값',int(df.isna().sum().sum()))
        d.metric('상수 컬럼',int((audit['고유값']<=1).sum()))
        num_feat_cnt = len([c for c in FEATURES if c not in CATEGORICAL])
        cat_feat_cnt = len(CATEGORICAL)
        st.caption(f"입력 후보 Feature {len(FEATURES)}개 (수치형 {num_feat_cnt}개 · 범주형 {cat_feat_cnt}개: {', '.join(CATEGORICAL)}). 후속 분석에 필요한 원본 컬럼을 유지하고, 입력 제외 및 결측 대체는 모델 학습 단계에서 처리합니다.")
        with st.expander('전체 컬럼 및 제외 이유'):
            st.dataframe(audit,hide_index=True,use_container_width=True)
        with st.expander('데이터 분할 상세'):
            summary=pd.DataFrame([{'구분':n,'Wafer':len(p),'LOT':p.LOT.nunique()}
                                  for n,p in zip(['Train','Test'],parts)])
            st.dataframe(summary,hide_index=True,use_container_width=True)
            st.caption(f'Train/Test 공통 LOT: {len(set(train.LOT)&set(test.LOT))}개. '
                       '무작위 Wafer 분할은 미래 LOT 독립 평가와 다릅니다.')
        with st.expander('Train 데이터 미리보기'):
            st.dataframe(train.head(100),use_container_width=True)
        st.info('다음: ② EDA 분석에서 두께 분포와 공정 변수별 경향을 확인하세요.')
    elif page=='② EDA 분석':
        st.header('탐색적 데이터 분석 (EDA)')
        st.caption('상세 탐색은 Train 데이터 기준입니다. 최종 Test 결과는 모델 평가에서 확인하세요.')
        st.caption('라벨 기준: '+{'sigma':f'± {sigma:g}σ (통계 기준)','manual':'사용자 지정 임시 Spec',
                                     'cpk':f'목표 Cpk {goal:g} 역산'}[mode]
                   +' · 변경은 ③ Spec 및 Labeling에서 설정')
        section=st.radio('EDA 분석 항목',['분포 분석','LOT / Wafer Trend',
                                          'Chamber / Precursor','상관관계','기초통계','양·불량 비교'],
                         horizontal=True,key='eda_section')
        purposes={'기초통계':'평균, 표준편차, 결측 및 변수의 변동을 확인합니다.',
                  '분포 분석':'목표 두께 주변에 데이터가 모이는지, 산포와 이상치가 얼마나 큰지 확인합니다.',
                  'LOT / Wafer Trend':'시간에 따른 공정 변화와 LOT별 이상 경향을 확인합니다.',
                  'Chamber / Precursor':'설비 또는 전구체에 따라 평균과 산포가 다른지 비교합니다.',
                  '상관관계':'입력 공정 조건과 출력 결과의 관계를 탐색합니다.',
                  '양·불량 비교':'현재 라벨 기준에서 두 그룹의 공정 조건 차이를 탐색합니다.'}
        st.write(purposes[section])
        scope=train
        output_choices=[c for c in ['Depo_THK','Particle','EDGE CENTER','POST THK AVG','POST PC'] if c in scope]
        numerical=eda_numeric_columns(scope)

        def download_table(table,name):
            st.download_button('CSV 다운로드',table.to_csv(index=False).encode('utf-8-sig'),
                               f'EDA_{name}_v9.csv','text/csv',key='eda_dl_'+name)

        def fig_show(fig):
            st.pyplot(fig)
            plt.close(fig)

        def label_bounds(target):
            if target not in ['Depo_THK','Particle']:
                return None,None
            r=limits.loc[limits.Target==target].iloc[0]
            return (None if pd.isna(r.Lower) else float(r.Lower),
                    None if pd.isna(r.Upper) else float(r.Upper))

        def bound_lines(ax,target,orientation='v'):
            low,high=label_bounds(target)
            draw=ax.axvline if orientation=='v' else ax.axhline
            if low is not None: draw(low,color='#dc2626',linestyle='--',label=f'Label lower: {low:.2f}')
            if high is not None: draw(high,color='#dc2626',linestyle='--',label=f'Label upper: {high:.2f}')
            if target=='Depo_THK': draw(4000,color='#15803d',linestyle=':',label='Target 4000')
            if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8,loc='best')

        def compact_ticks(ax,labels,maximum=12):
            step=max(1,int(np.ceil(len(labels)/maximum)))
            ix=np.arange(0,len(labels),step)
            ax.set_xticks(ix,labels=[str(labels[i]) for i in ix],rotation=35,ha='right')

        if section=='기초통계':
            st.subheader('수치 컬럼 기초통계')
            stats=eda_summary(scope)
            st.dataframe(stats.round(4),hide_index=True,use_container_width=True)
            st.caption('Std은 표본 표준편차, CV는 100 × Std / Mean. 섭씨 온도 등 비율 척도가 아닌 값은 CV를 표시하지 않습니다.')
            download_table(stats,'summary')
            with st.expander('전체 컬럼 품질 확인'):
                audit=feature_audit(scope)
                st.dataframe(audit,hide_index=True,use_container_width=True)
        elif section=='분포 분석':
            c=st.selectbox('분석 컬럼',output_choices+[x for x in numerical if x not in output_choices],key='eda_dist_col')
            with st.expander('그래프 설정'):
                bins=st.slider('Histogram 구간 수',10,100,40,5)
            x=eda_clean(scope[c]).dropna()
            if x.empty:
                st.warning('유효 데이터가 없습니다.')
            else:
                a,b,d,e=st.columns(4); a.metric('Mean',f'{x.mean():,.2f}')
                b.metric('Median',f'{x.median():,.2f}'); d.metric('Std',f'{x.std():,.2f}')
                e.metric('Min / Max',f'{x.min():,.2f} / {x.max():,.2f}')
                if c=='Depo_THK':
                    st.info(f'분석 결과: 평균 {x.mean():,.1f} Å, 목표 4,000 Å 대비 {x.mean()-4000:+,.1f} Å. '
                            f'표준편차는 {x.std():,.1f} Å입니다.')
                fig,axes=plt.subplots(1,2,figsize=(10,3.5),gridspec_kw={'width_ratios':[3,1]},layout='constrained')
                axes[0].hist(x,bins=bins,color='#80aadd',edgecolor='white')
                axes[0].axvline(x.mean(),color='#334155',label='Mean')
                bound_lines(axes[0],c); axes[0].set(xlabel=c,ylabel='Wafer count')
                axes[1].boxplot(x,patch_artist=True,boxprops={'facecolor':'#dbeafe'})
                axes[1].set(xticks=[],ylabel=c)
                fig_show(fig)
                q1,q3=x.quantile([.25,.75]); iqr=q3-q1
                tail=(x<q1-1.5*iqr)|(x>q3+1.5*iqr)
                st.metric('IQR 기준 이상치 후보',f'{int(tail.sum()):,}장')
                st.caption('IQR 이상치 후보는 통계적 탐색 대상이며 현재 품질 라벨과는 다른 기준입니다.')
                if c in ['Depo_THK','Particle']:
                    lab=scope[c+'_y']; st.metric('현재 라벨 기준 이탈',f'{int(lab.sum()):,}장 ({lab.mean()*100:.2f}%)')
        elif section=='LOT / Wafer Trend':
            c=st.selectbox('Trend 결과 변수',output_choices,key='eda_trend_target')
            level=st.radio('표시 단위',['LOT 평균','Wafer 개별'],horizontal=True)
            trend=eda_lot_trend(scope,c)
            if level=='LOT 평균':
                fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,layout='constrained')
                t=np.arange(len(trend))
                axes[0].plot(t,trend.Mean,color='#2563eb',marker='o',markersize=2.8)
                axes[0].fill_between(t,trend.Min.to_numpy(dtype=float),trend.Max.to_numpy(dtype=float),color='#93c5fd',alpha=.22,label='LOT min–max')
                if c=='Depo_THK': axes[0].axhline(4000,color='#15803d',ls=':',label='Target 4000')
                axes[0].legend(fontsize=8); axes[0].set_ylabel('LOT mean / range')
                axes[1].plot(t,trend.Std,color='#b45309',marker='o',markersize=2)
                axes[1].set_ylabel('Within-LOT std'); axes[1].set_xlabel('LOT')
                compact_ticks(axes[1],trend.LOT.tolist())
                for ax in axes: ax.grid(alpha=.2)
                fig_show(fig)
                st.caption('개별 Wafer용 라벨 경계를 LOT 평균의 관리한계로 적용하지 않습니다.')
            else:
                order=scope.sort_values(['TKIN time','LOT','WF'])
                fig,ax=plt.subplots(figsize=(11,4),layout='constrained')
                ax.plot(np.arange(len(order)),order[c],color='#64748b',linewidth=.7)
                if c+'_y' in order:
                    ix=np.flatnonzero(order[c+'_y'].to_numpy()==1)
                    ax.scatter(ix,order[c].iloc[ix],s=12,color='#dc2626',label='Label 1')
                bound_lines(ax,c,'h'); ax.set(xlabel='Wafer order (time / LOT / WF)',ylabel=c); ax.grid(alpha=.2)
                fig_show(fig)
            with st.expander('LOT별 통계 / 개별 Wafer 상세'):
                st.subheader('LOT별 통계 및 라벨 이탈률')
                st.dataframe(trend.round(3),hide_index=True,use_container_width=True)
                download_table(trend,'lot_'+c.replace(' ','_'))
                if 'Bad (%)' in trend:
                    st.subheader('이탈률이 높은 LOT')
                    st.dataframe(trend.sort_values(['Bad (%)','Bad'],ascending=False).head(10).round(3),hide_index=True)
                lot=st.selectbox('상세 조회 LOT',trend.LOT.tolist())
                detail=scope.loc[scope.LOT==lot].sort_values('WF')
                fig,ax=plt.subplots(figsize=(9,3.2),layout='constrained')
                ax.plot(detail.WF,detail[c],marker='o',color='#2563eb')
                bound_lines(ax,c,'h'); ax.set(xlabel='Wafer ID',ylabel=c); ax.grid(alpha=.2)
                fig_show(fig)
                st.dataframe(detail,hide_index=True,use_container_width=True)
        elif section=='Chamber / Precursor':
            c=st.selectbox('비교 결과 변수',output_choices,key='eda_group_target')
            group=st.radio('그룹 기준',['Chamber','Precursor','Chamber + Precursor'],horizontal=True)
            keys=group.split(' + ')
            stats=eda_group_stats(scope,c,keys)
            labels=stats[keys].fillna('(missing)').astype(str).agg(' / '.join,axis=1).tolist()
            unit=' Å' if c in ['Depo_THK','POST THK AVG'] else ''
            st.subheader('그룹별 결과 비교')
            display=st.radio('비교 지표',['표준편차','평균','라벨 이탈률'] if 'Bad (%)' in stats else ['표준편차','평균'],
                             horizontal=True)
            col={'표준편차':'Std','평균':'Mean','라벨 이탈률':'Bad (%)'}[display]
            fig,ax=plt.subplots(figsize=(8,3.0),layout='constrained')
            vals=stats[col].to_numpy(dtype=float)
            valid=stats['Std'].dropna()
            colors=['#D99152' if np.isfinite(v) and len(valid) and v==valid.max() and col=='Std'
                    else '#6493CD' for v in vals]
            bars=ax.bar(labels,vals,color=colors)
            ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
            if len(labels)>5: ax.tick_params(axis='x',labelrotation=30)
            ax.set_ylabel(col); ax.margins(y=.18); ax.grid(axis='y',alpha=.2)
            fig_show(fig)
            keep=keys+['N','Mean','Std']+(['Bad (%)'] if 'Bad (%)' in stats else [])
            st.dataframe(stats[keep].round(2).rename(columns={'N':'Wafer','Mean':'평균','Std':'표준편차','Bad (%)':'이탈률 (%)'}),
                         hide_index=True,use_container_width=True)
            if len(valid)>1:
                high=valid.idxmax(); low=valid.idxmin()
                st.info(f'분석 결과: {labels[high]}의 표준편차 {valid[high]:,.2f}{unit}가 가장 크고, '
                        f'{labels[low]}의 {valid[low]:,.2f}{unit}가 가장 작습니다.')
            st.caption('그룹별 공정 조건과 웨이퍼 수가 다르므로 그룹 차이만으로 원인을 확정할 수 없습니다.')
            groups=[]; names=[]
            for _,r in stats.iterrows():
                mask=pd.Series(True,index=scope.index)
                for k in keys:
                    mask &= scope[k].isna() if pd.isna(r[k]) else scope[k].eq(r[k])
                x=eda_clean(scope.loc[mask,c]).dropna()
                if len(x):
                    groups.append(x.to_numpy()); names.append(' / '.join(str(r[k]) for k in keys))
            with st.expander('Box plot / 이탈률 / 그룹별 Recipe 상세'):
                if groups:
                    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
                    axes[0].boxplot(groups,patch_artist=True,boxprops={'facecolor':'#dbeafe'})
                    axes[0].set_xticks(np.arange(1,len(names)+1),labels=names,rotation=30,ha='right')
                    bound_lines(axes[0],c,'h'); axes[0].set_ylabel(c)
                    if 'Bad (%)' in stats:
                        v=stats['Bad (%)']; ylab='Label 1 (%)'
                    else:
                        v=stats['Std']; ylab='Std'
                    axes[1].bar(np.arange(len(stats)),v,color='#80aadd')
                    compact_ticks(axes[1],labels); axes[1].set_ylabel(ylab)
                    for ax in axes: ax.grid(axis='y',alpha=.2)
                    fig_show(fig)
                st.caption('그룹별 웨이퍼 수와 Recipe 차이를 확인해야 합니다. 그룹 차이만으로 설비나 Precursor의 인과 효과를 확정할 수 없습니다.')
                st.subheader('그룹별 주요 입력 조건')
                numeric_features=[x for x in FEATURES if x not in CATEGORICAL]
                medians=scope.groupby(keys,dropna=False)[numeric_features].median().reset_index()
                st.dataframe(medians.round(3),hide_index=True,use_container_width=True)
            download_table(stats,'group_'+group.replace(' ','_'))
        elif section=='상관관계':
            st.subheader('수치형 입력 변수 및 Output 간 상관관계')
            method=st.radio('상관계수',['pearson','spearman'],horizontal=True,
                            format_func=lambda x:'Pearson (선형)' if x=='pearson' else 'Spearman (순위)')
            choices=[c for c in FEATURES if c not in CATEGORICAL]+output_choices
            yfocus=st.selectbox('먼저 확인할 결과 변수',output_choices,key='corr_focus')
            in_cols=[c for c in FEATURES if c not in CATEGORICAL]
            rank=eda_correlations(scope,in_cols+[yfocus],method)
            if yfocus in rank and len(rank)>1:
                vals=rank[yfocus].drop(labels=yfocus).dropna().sort_values(key=lambda x:x.abs(),ascending=False)
                top=vals.head(8).sort_values()
                fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
                ax.barh(top.index,top.values,color=['#6493CD' if v>=0 else '#D99152' for v in top])
                ax.set(xlim=(-1,1),xlabel='Correlation'); ax.axvline(0,color='#64748b')
                fig_show(fig)
                if len(vals): st.info(f'분석 결과: {vals.index[0]}의 상관계수 {vals.iloc[0]:+.3f}가 절댓값 기준 가장 큽니다. 인과관계는 아닙니다.')
            chosen=st.multiselect('상세 상관행렬 컬럼',choices,default=in_cols[:5]+[output_choices[0]],key='eda_corr_cols')
            with st.expander('상세 상관행렬'):
                corr=eda_correlations(scope,chosen,method)
                if len(corr)<2:
                    st.warning('변동이 있는 수치 컬럼을 두 개 이상 선택하세요.')
                else:
                    n=len(corr)
                    fig,ax=plt.subplots(figsize=(max(6,n*.52+2),max(5,n*.47+2)),layout='constrained')
                    im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
                    ax.set_xticks(np.arange(n),labels=corr.columns,rotation=55,ha='right',fontsize=8)
                    ax.set_yticks(np.arange(n),labels=corr.index,fontsize=8)
                    for i in range(n):
                        for j in range(n):
                            v=corr.iloc[i,j]
                            if pd.notna(v):
                                ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=7,
                                        color='white' if abs(v)>.62 else '#111827')
                    fig.colorbar(im,ax=ax,shrink=.7,label=method.title())
                    fig_show(fig)
                    st.dataframe(corr.round(3),use_container_width=True)
                    download_table(corr.reset_index(names='Column'),'correlation_'+method)
            st.caption('상수 컬럼은 제외됩니다. POST 계측값 및 Output은 분석에만 사용하며 모델 입력으로 추가되지 않습니다.')
            with st.expander('공정 변수와 결과 산점도'):
                st.subheader('공정 변수와 결과 간 Scatter Plot')
                xcol=st.selectbox('X: 공정 변수',[c for c in FEATURES if c not in CATEGORICAL])
                ycol=st.selectbox('Y: Output',output_choices,key='eda_scatter_y')
                color=st.radio('색상 기준',['Chamber','Precursor','양·불량'],horizontal=True)
                colorcol=ycol+'_y' if color=='양·불량' and ycol+'_y' in scope else (color if color!='양·불량' else None)
                fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
                if colorcol:
                    for k,g in scope.groupby(colorcol,dropna=False):
                        ax.scatter(eda_clean(g[xcol]),eda_clean(g[ycol]),s=11,alpha=.5,label=str(k))
                    ax.legend(fontsize=8)
                else: ax.scatter(eda_clean(scope[xcol]),eda_clean(scope[ycol]),s=11,alpha=.5,color='#2563eb')
                ax.set(xlabel=xcol,ylabel=ycol); ax.grid(alpha=.2); fig_show(fig)
                r=eda_correlations(scope,[xcol,ycol],method)
                if xcol in r and ycol in r: st.metric(method.title()+' correlation',f'{r.loc[xcol,ycol]:.3f}')
                st.caption('상관계수는 인과관계가 아니며 레시피 및 그룹별 혼재 영향을 받을 수 있습니다.')
        elif section=='양·불량 비교':
            target=st.radio('라벨 기준',['Depo_THK','Particle'],horizontal=True,key='eda_label_target')
            labels=scope[target+'_y']; good=int((labels==0).sum()); bad=int((labels==1).sum())
            lo,hi=label_bounds(target)
            a,b,c=st.columns(3); a.metric('양품 라벨 (0)',f'{good:,}')
            b.metric('불량 라벨 (1)',f'{bad:,}'); c.metric('이탈률',f'{100*labels.mean():.2f}%')
            st.caption(f'현재 라벨링 기준: {mode} | Lower: {lo if lo is not None else "—"} | Upper: {hi if hi is not None else "—"}')
            if good==0 or bad==0:
                st.warning('양·불량 두 그룹이 모두 존재해야 비교할 수 있습니다. 라벨 기준을 확인하세요.')
            else:
                comparison=eda_label_compare(scope,target)
                st.subheader('입력 Feature별 양·불량 그룹 비교')
                st.dataframe(comparison.round(4),hide_index=True,use_container_width=True)
                valid=comparison.dropna(subset=['Standardized difference']).head(12).iloc[::-1]
                if len(valid):
                    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
                    vals=valid['Standardized difference']
                    ax.barh(valid.Feature,vals,color=['#dc2626' if v>0 else '#2563eb' for v in vals])
                    ax.axvline(0,color='#64748b'); ax.set_xlabel('(Bad mean - Good mean) / Overall std')
                    ax.grid(axis='x',alpha=.2); fig_show(fig)
                st.caption('표준화 평균차는 서로 다른 단위의 Feature 차이를 비교하는 탐색 지표입니다. 모델 중요도, 유의성 또는 원인 증명은 아닙니다.')
                download_table(comparison,'labels_'+target)
                for cat in CATEGORICAL:
                    st.subheader(cat+'별 이탈률')
                    st.dataframe(eda_group_stats(scope,target,[cat]).round(3),hide_index=True)
                feat=st.selectbox('그룹별 상세 분포',[c for c in FEATURES if c not in CATEGORICAL])
                fig,ax=plt.subplots(figsize=(8,3.6),layout='constrained')
                x0=eda_clean(scope.loc[labels==0,feat]).dropna(); x1=eda_clean(scope.loc[labels==1,feat]).dropna()
                if len(x0) and len(x1):
                    bins=np.histogram_bin_edges(pd.concat([x0,x1]),bins=30)
                    ax.hist(x0,bins=bins,density=True,alpha=.5,label='Good (0)',color='#2563eb')
                    ax.hist(x1,bins=bins,density=True,alpha=.5,label='Bad (1)',color='#dc2626')
                    ax.set(xlabel=feat,ylabel='Density'); ax.legend()
                fig_show(fig)
            with st.expander('이탈 Wafer 목록'):
                st.subheader('이탈 Wafer 목록')
                bad_rows=scope.loc[labels==1].sort_values(['TKIN time','LOT','WF'])
                st.dataframe(bad_rows,hide_index=True,use_container_width=True)
                download_table(bad_rows,'bad_wafer_'+target)
    elif page=='③ Spec 및 Labeling':
        st.divider()
        st.subheader('라벨링 결과')
        label_target=st.radio('라벨링 결과 확인',['Depo_THK','Particle'],horizontal=True)
        lr=limits.loc[limits.Target==label_target].iloc[0]
        n=int(train[label_target+'_y'].sum())
        a,b,c=st.columns(3)
        a.metric('양품 라벨 (0)',f'{len(train)-n:,}장')
        b.metric('불량 라벨 (1)',f'{n:,}장')
        c.metric('기준 이탈률',f'{100*n/len(train):.2f}%')
        st.caption('임시 기준 이탈 라벨이며 실제 제품 불량 판정은 아닙니다. 기준은 위 라벨링 기준 선택에서 변경할 수 있습니다.')
        st.dataframe(limits[['Target','Lower','Upper']].round(2).rename(columns={'Lower':'라벨 하한','Upper':'라벨 상한'}),
                     hide_index=True,use_container_width=True)
        st.subheader('관리한계와 규격한계')
        st.info('UCL/LCL은 통계적 관리 기준, USL/LSL은 품질 허용 기준입니다. 아래 관리 경계는 Train 평균 ± 3 × 전체 표준편차로 계산한 참고값이며 실제 관리도 한계는 아닙니다.')
        st.caption('Cp/Cpk: LOT 내 합동 표준편차 사용 (LOT를 합리적 부분군으로 가정). Pp/Ppk: 전체 표준편차 사용. 공정 안정성·동일 제품/레시피 확인 전에는 잠정 지표로 해석하세요.')
        with st.expander('Output 상세 공정능력표'):
            st.subheader('Output 기준 및 공정능력')
            output_cols=['Target','Mode','Mean','Std overall','Std within LOT','LCL','UCL','LSL','USL','Cp','Cpu','Cpl','Cpk','Pp','Ppk','Spec out (%)']
            st.dataframe(limits[output_cols].round(3),hide_index=True,use_container_width=True)
            if mode=='sigma':
                st.caption('통계 기준만 선택한 상태: 제품 Spec이 없으므로 Cp/Cpk 및 Pp/Ppk는 계산하지 않습니다.')
            elif mode=='cpk':
                st.warning('목표 Cpk 역산 후 동일 Train의 Cpk는 목표값이 되므로 독립적인 공정능력 평가가 아닙니다.')
            else:
                st.caption('사용자가 입력한 임시 Spec 기준의 계산 결과입니다. Particle은 USL만 사용하므로 Cp/Cpl은 표시되지 않습니다.')
        with st.expander('Feature별 규격 설정 및 공정능력'):
            st.subheader('Feature별 규격 설정 및 공정능력')
            numerics=[c for c in train.select_dtypes(include='number').columns
                      if c not in ['WF','TKIN time','Depo_THK_y','Particle_y','Depo_THK','Particle']]
            editor_id=(hashlib.sha256(data).hexdigest(),tuple(numerics))
            saved_input_specs=st.session_state.setdefault('pj3_input_specs',{})
            if previous_page!=page or st.session_state.get('pj3_editor_id')!=editor_id:
                st.session_state['pj3_editor_id']=editor_id
                st.session_state['pj3_editor_base']=saved_input_specs.get(
                    editor_id,pd.DataFrame({'Feature':numerics,'LSL':[np.nan]*len(numerics),'USL':[np.nan]*len(numerics)})).copy()
                # Fresh widget key on re-entry. Its edit offsets are relative to this baseline.
                st.session_state['pj3_editor_rev']=st.session_state.get('pj3_editor_rev',0)+1
            input_table=st.session_state['pj3_editor_base']
            st.caption('입력 Feature 및 기타 수치 컬럼의 규격은 알고 있는 경우에만 입력하세요. 비어 있으면 미설정으로 처리합니다. 위 Output 라벨링에는 영향을 주지 않습니다.')
            edited=st.data_editor(input_table,disabled=['Feature'],hide_index=True,use_container_width=True,
                                  column_config={'LSL':st.column_config.NumberColumn('LSL',format='%.4f'),
                                                 'USL':st.column_config.NumberColumn('USL',format='%.4f')},
                                  key=f"feature_spec_editor_{st.session_state['pj3_editor_rev']}")
            saved_input_specs[editor_id]=edited.copy()
            rows=[]; invalid=[]
            for _,r in edited.iterrows():
                lo=None if pd.isna(r.LSL) else float(r.LSL)
                hi=None if pd.isna(r.USL) else float(r.USL)
                try:
                    rows.append({'Feature':r.Feature,**capability(train,r.Feature,lo,hi)})
                except ValueError as e:
                    invalid.append(f'{r.Feature}: {e}')
            if invalid:
                st.warning('규격 입력 확인: '+' / '.join(invalid))
            cap_table=pd.DataFrame(rows)
            st.dataframe(cap_table.round(4),hide_index=True,use_container_width=True)
            st.download_button('Feature 공정능력 CSV',cap_table.to_csv(index=False).encode('utf-8-sig'),'feature_capability_v9.csv','text/csv')
        st.subheader('분포 및 시간순 추세')
        selected=st.selectbox('분석 변수',[label_target]+[x for x in ['Depo_THK','Particle']+numerics if x!=label_target])
        if selected in ['Depo_THK','Particle']:
            r=limits.loc[limits.Target==selected].iloc[0]
            lo=None if pd.isna(r.LSL) else r.LSL
            hi=None if pd.isna(r.USL) else r.USL
            label_lo=None if pd.isna(r.Lower) else r.Lower
            label_hi=None if pd.isna(r.Upper) else r.Upper
        else:
            row=edited.loc[edited.Feature==selected].iloc[0]
            lo=None if pd.isna(row.LSL) else float(row.LSL)
            hi=None if pd.isna(row.USL) else float(row.USL)
            label_lo=label_hi=None
        try:
            stat=capability(train,selected,lo,hi)
        except ValueError as e:
            st.warning(str(e)); stat=capability(train,selected); lo=hi=None
        a,b,c,d=st.columns(4)
        def fmt(v): return f'{v:.3f}' if v is not None and np.isfinite(v) else '—'
        a.metric('Mean',fmt(stat['Mean'])); b.metric('Std (overall)',fmt(stat['Std overall']))
        c.metric('Cp',fmt(stat['Cp'])); d.metric('Cpk',fmt(stat['Cpk']))
        x=pd.to_numeric(train[selected],errors='coerce').replace([np.inf,-np.inf],np.nan)
        lines=[('Mean',stat['Mean'],'#64748b','--'),('LCL (ref.)',stat['LCL'],'#2563eb','--'),
               ('UCL (ref.)',stat['UCL'],'#2563eb','--'),('LSL',lo,'#dc2626','-'),('USL',hi,'#dc2626','-')]
        if mode=='sigma' and selected in ['Depo_THK','Particle'] and sigma!=3:
            lines += [('Label lower',label_lo,'#9333ea',':'),('Label upper',label_hi,'#9333ea',':')]
        fig,ax=plt.subplots(figsize=(10,3.7),layout='constrained')
        ax.hist(x.dropna(),bins=40,color='#8eb8df',edgecolor='white')
        for name,v,color,style in lines:
            if v is not None and np.isfinite(v): ax.axvline(v,color=color,linestyle=style,label=f'{name}: {v:.2f}')
        ax.set(xlabel=selected,ylabel='Wafer count'); ax.grid(axis='y',alpha=.2)
        ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.22),ncol=3)
        st.pyplot(fig); plt.close(fig)
        with st.expander('시간순 관리 경계 상세'):
            ordered=train.sort_values(['TKIN time','LOT','WF'])
            fig,ax=plt.subplots(figsize=(10,3.5),layout='constrained')
            ax.plot(np.arange(len(ordered)),pd.to_numeric(ordered[selected],errors='coerce'),color='#64748b',linewidth=.75,alpha=.8)
            for name,v,color,style in lines:
                if v is not None and np.isfinite(v): ax.axhline(v,color=color,linestyle=style,label=f'{name}: {v:.2f}')
            ax.set(xlabel='Train wafer order',ylabel=selected); ax.grid(alpha=.2)
            ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.22),ncol=3)
            st.pyplot(fig); plt.close(fig)
        with st.expander('목표 Cpk 기반 임시 규격 역산 실습'):
            rev_goal=st.number_input('목표 Cpk (실습)',min_value=.1,max_value=5.,value=1.33,step=.01)
            side=st.radio('규격 방향',['both','upper','lower'],format_func=lambda v:{'both':'양측','upper':'상한만','lower':'하한만'}[v],horizontal=True)
            try:
                rlo,rhi=reverse_spec(train,selected,rev_goal,side)
                a,b=st.columns(2); a.metric('역산 LSL',fmt(rlo)); b.metric('역산 USL',fmt(rhi))
                st.caption('Train 평균 중심 및 LOT 내 합동 표준편차를 사용한 가상 규격. 결과를 자동으로 적용하지 않습니다.')
            except ValueError as e:
                st.warning(str(e))
    elif page=='④ Feature 선정':
        st.subheader('Feature 사용 여부 및 제외 이유')
        audit=feature_audit(train)
        audit.loc[(audit.Column.isin(FEATURES)) & (~audit.Column.isin(features)),'사용']='사용자 제외'
        a,b=st.columns(2); a.metric('사용 Feature',len(features)); b.metric('제외 컬럼',len(audit)-len(features))
        st.subheader('X에 사용하는 변수')
        st.dataframe(audit.loc[audit.Column.isin(features),['Column','이유']],hide_index=True,use_container_width=True)
        st.subheader('X에서 제외하는 변수')
        st.dataframe(audit.loc[~audit.Column.isin(features),['Column','이유','사용']],hide_index=True,use_container_width=True)
        st.info('POST 계측 및 실제 정답은 원본에서 삭제하지 않고 모델 입력에서만 제외합니다. Chamber / Precursor는 One-Hot Encoding, 수치형은 StandardScaler를 사용합니다.')
        st.caption('결측 대체, 인코딩, 스케일링은 Train에서만 학습합니다. LOT·시간 정보는 분할에만 사용합니다.')
    else:
        task='FDC' if page=='⑤ 분류 모델 (FDC)' else 'VM'
        if page=='⑦ 예측 실습':
            task=st.radio('모델 종류',['FDC','VM'],horizontal=True)
        target=st.radio('예측 대상',['Depo_THK','Particle'],format_func=lambda x: '추가 증착량 (Depo_THK)' if x=='Depo_THK' else 'Particle 증가량',horizontal=True)
        st.header('양·불량 예측' if task=='FDC' else '실제 수치 예측')
        st.caption('X = 공정 조건 | y = '+(target+'_y (양품 0 / 불량 1)' if task=='FDC' else target+' (실제 수치)'))
        st.caption(f'입력 Feature {len(features)}개 · 변경은 ④ Feature 선정에서 설정')
        st.caption('예측 시점: 메인 공정 종료 직후, POST 계측 전')
        with st.expander('성능 지표를 쉽게 이해하기'):
            if task=='FDC':
                st.write('Accuracy: 전체 정답 비율 · Precision: 불량으로 예측한 것 중 실제 불량 비율 · '
                         'Recall: 실제 불량 중 찾아낸 비율 · F1: Precision과 Recall의 조화평균 (높을수록 좋음)')
            else:
                st.write('MAE: 평균 절대 오차 · RMSE: 큰 오차에 더 민감한 오차 지표 (작을수록 좋음) · '
                         'R²: 평균 예측 대비 설명력 (1에 가까울수록 좋고 음수도 가능)')
        active_limit=limits.loc[limits.Target==target,['Mode','Lower','Upper']]
        if task=='FDC':
            st.dataframe(active_limit.round(3),hide_index=True,use_container_width=True)
        balance='weighted'
        if task=='FDC':
            balance=st.radio('불균형 처리 방법',['weighted','1:1'],format_func=lambda x:'전체 Train + 클래스 가중치 (KNN 제외)' if x=='weighted' else 'Train 양품:불량 1:1 언더샘플링',horizontal=True)
            st.caption('1:1 설정도 Validation/Test의 원래 양·불량 비율은 유지합니다.')
        key=(sigma,mode,spec_tuple,goal,task,target,tuple(features),balance,method)
        if not features:
            st.warning('Feature를 최소 1개 선택하세요.'); st.stop()
        dataset_id=hashlib.sha256(data).hexdigest()
        if task=='FDC':
            history=st.session_state.get('fdc_validation_history',{})
            past=[v for k,v in history.items() if k[0]==dataset_id and v['Target']==target]
            if past:
                with st.expander('라벨링 기준별 Validation 성능 비교 기록'):
                    st.dataframe(pd.DataFrame(past).round(4),hide_index=True,use_container_width=True)
                    st.caption('규격이 달라지면 불량의 정의도 바뀝니다. F1만 보고 규격의 적절성을 결정하지 마세요.')
        if st.button('모델 학습 / 비교',type='primary'):
            st.session_state['trained_key']=key
            st.session_state['trained_data']=data
        if st.session_state.get('trained_key')!=key or st.session_state.get('trained_data')!=data:
            st.info('설정 후 모델 학습 / 비교 버튼을 눌러주세요.'); st.stop()
        try:
            with st.spinner('Train 학습 및 Validation 성능 비교 중...'):
                result=fit(data,sigma,mode,spec_tuple,goal,task,target,tuple(features),balance,method)
        except Exception as e:
            st.error(str(e)); st.stop()
        if task=='FDC':
            history=st.session_state.setdefault('fdc_validation_history',{})
            row=result['results'].iloc[0]
            bound=limits.loc[limits.Target==target].iloc[0]
            history[(dataset_id,key)]={'Target':target,'Mode':mode,'Lower':bound.Lower,'Upper':bound.Upper,
                                      'Feature count':len(features),'Features':', '.join(features),'Balance':balance,
                                      'CV Validation bad sum':int(result['fold_info']['Validation Bad'].sum()),'Split':method,'Model':result['best'],
                                      'Validation Precision':row['Validation Precision'],
                                      'Validation Recall':row['Validation Recall'],'Validation F1':row['Validation F1']}
        if result['omitted']:
            st.warning('미설치로 제외된 모델: '+', '.join(result['omitted']))
        if result['errors']:
            st.warning('일부 모델 학습 실패: '+str(result['errors']))
        if page=='⑦ 예측 실습':
            st.subheader('공정 조건 입력 및 예측')
            st.caption('학습 데이터의 한 웨이퍼 조건을 초기값으로 사용합니다. 변경된 조건의 실제 품질을 보증하지 않습니다.')
            base=train.iloc[0]
            values={}
            with st.form('predict'):
                id_a, id_b, id_c = st.columns(3)
                sim_lot = id_a.text_input('LOT (알람 표시용)', value=str(base['LOT']))
                sim_wf = id_b.number_input('WF (알람 표시용)', value=int(base['WF']), step=1)
                sim_time = id_c.text_input('TKIN time (알람 표시용)', value=str(round(float(base['TKIN time']), 2)))
                for i,c in enumerate(features):
                    if c in CATEGORICAL:
                        opts=sorted(train[c].dropna().unique().tolist())
                        values[c]=st.selectbox(c,opts,index=opts.index(base[c]) if base[c] in opts else 0)
                    else:
                        s=train[c].dropna(); v=float(base[c]) if pd.notna(base[c]) else float(s.median())
                        values[c]=st.number_input(c,value=v,format='%.4f')
                submit=st.form_submit_button('예측 실행')
            if submit:
                ood=[c for c in features if c not in CATEGORICAL and not train[c].min()<=values[c]<=train[c].max()]
                if ood: st.warning('학습 범위를 벗어난 입력: '+', '.join(ood))
                p=predict_one(result,values)
                if task=='FDC':
                    st.metric('예측 결과','불량 (1)' if p==1 else '양품 (0)')
                    if int(p) == 1:
                        st.error('🚨 [INTERLOCK] 불량이 예측되었습니다.')
                        b_row = limits.loc[limits.Target==target].iloc[0]
                        lo = None if pd.isna(b_row.Lower) else float(b_row.Lower)
                        hi = None if pd.isna(b_row.Upper) else float(b_row.Upper)
                        limit_str = format_limit_str(lo, hi, target)
                        # POST 계측 전 시나리오이므로 동일 조건의 VM 모델 예측값을 추정값으로 병기
                        vm_val_str = 'VM 예측 미실행'
                        try:
                            vm_res = fit(data, sigma, mode, spec_tuple, goal, 'VM', target, tuple(features), balance, method)
                            vm_pred = float(predict_one(vm_res, values))
                            unit = ' Å' if target == 'Depo_THK' else ''
                            vm_val_str = f'VM 추정: {vm_pred:,.2f}{unit}'
                        except Exception:
                            pass
                        guide = suggest_adjustments(result, values=values, train_df=train, target=target)
                        alarm_info = {
                            'time': sim_time,
                            'lot': sim_lot,
                            'wf': int(sim_wf),
                            'target': target,
                            'limit_str': limit_str,
                            'value_str': vm_val_str,
                            'source': f"⑦ 예측 실습 ({result['best']})",
                            'guide': guide,
                        }
                        st.session_state['pj3_last_alarm'] = alarm_info
                        st.markdown('**권장 확인 / 수정 인자**')
                        st.info(guide)
                        if auto_discord and discord_url:
                            ok, msg = send_discord_alarm(discord_url, alarm_info)
                            if ok:
                                st.success(f'Discord 자동 알람 발송 완료 ({msg})')
                            else:
                                st.warning(f'Discord 자동 알람 실패: {msg}')
                    else:
                        st.session_state.pop('pj3_last_alarm', None)
                        st.success('정상 (양품 예측) — Interlock 미발동')
                else:
                    st.metric('예측 추가 증착량' if target=='Depo_THK' else '예측 Particle 증가량',f'{p:,.2f}')
                    if p<0 and target=='Particle': st.warning('음수 예측값은 물리적으로 해석할 수 없습니다.')
                st.caption('교육용 모델 예측이며 실제 장비 Interlock 또는 계측 대체를 수행하지 않습니다.')
            if task=='FDC' and 'pj3_last_alarm' in st.session_state:
                if st.button('Discord 알람 다시 보내기', key='resend_discord_sim'):
                    ok, msg = send_discord_alarm(discord_url, st.session_state['pj3_last_alarm'])
                    (st.success if ok else st.warning)(msg)
        else:
            st.subheader('모델 성능 비교 | 3-Fold CV (Train 내부)')
            st.caption(f"전체 Train {len(train):,}장 · 선정 모델 최종 재학습 {result['fit_rows']:,}장")
            primary='F1' if task=='FDC' else 'R2'
            ranking=result['results']
            bestrow=ranking.iloc[0]
            a,b,c=st.columns(3)
            a.metric('선정 모델',result['best'])
            b.metric('검증 '+primary,f"{bestrow['Validation '+primary]:.3f}")
            c.metric('Train - 검증 차이',f"{bestrow['Gap (Train - Validation)']:+.3f}")
            st.dataframe(ranking[['Model','Train '+primary,'Validation '+primary,'Gap (Train - Validation)']].round(3),
                         hide_index=True,use_container_width=True)
            with st.expander('교차검증 및 전체 성능 지표'):
                st.dataframe(result['fold_info'].round(3),hide_index=True,use_container_width=True)
                st.caption('검증 점수는 3개 Fold 평균과 표준편차. 데이터 기반 라벨 경계 및 전처리는 각 Fold의 학습 데이터에서 산출합니다.')
                st.dataframe(ranking.round(4),hide_index=True,use_container_width=True)
            st.bar_chart(result['results'].set_index('Model')[[f'Train {primary}',f'Validation {primary}']])
            st.caption('Train−Validation 격차가 큰 모델은 과적합 가능성을 검토합니다. 단, 시간에 따른 공정 변화도 원인일 수 있습니다.')
            st.info(f"{result['best']} 모델이 교차검증 {primary}에서 가장 높았습니다. "
                    "Train/검증 차이는 과적합 점검에 활용합니다. 차이가 크다고 원인을 확정할 수는 없습니다.")
            if not st.checkbox('최종 Test 평가 표시',value=False,key='test_'+hashlib.sha256(repr((dataset_id,key)).encode()).hexdigest()[:16]):
                st.caption('Feature, 모델, 라벨링 기준은 Validation을 기준으로 비교하고 설정을 확정한 뒤 Test를 확인하세요.')
                st.stop()
            st.subheader('최종 선정 모델 | Holdout Test 평가')
            if method=='wafer':
                st.warning('미학습 Wafer 평가이나 같은 LOT가 포함될 수 있어 미래 LOT 일반화 성능으로 해석할 수 없습니다.')
            if task=='FDC' and test[target+'_y'].nunique()<2:
                st.warning('Test에 양품 또는 불량 한 종류만 있어 일부 분류 지표를 해석하기 어렵습니다.')
            cols=st.columns(len(result['test_metrics']))
            for c,(name,v) in zip(cols,result['test_metrics'].items()):
                c.metric(name,f'{v:.4f}')
            detail=result['detail']
            if task=='FDC':
                st.subheader('Confusion Matrix')
                cm=pd.DataFrame(result['confusion'],index=['실제 양품(0)','실제 불량(1)'],columns=['예측 양품(0)','예측 불량(1)'])
                st.dataframe(cm,use_container_width=True)
                st.caption('FN: 실제 불량을 양품으로 놓침 / FP: 실제 양품을 불량으로 판정')
                filter_opt=st.selectbox('예측 결과 필터',['전체','TP','TN','FP','FN'])
                show=detail if filter_opt=='전체' else detail[detail.Result==filter_opt]
                pred_bad = detail[detail['Predicted'] == 1].copy()
                st.subheader('🚨 Interlock 알람 발송 (Discord)')
                if pred_bad.empty:
                    st.caption('Test 데이터에서 불량(1)으로 예측된 Wafer가 없습니다.')
                else:
                    st.caption(f'불량 예측(TP·FP) Wafer {len(pred_bad):,}장 중 하나를 선택해 Discord 알람을 테스트 발송할 수 있습니다.')
                    option_labels = [
                        f"{r.LOT} | WF {int(r.WF)} | TKIN {r['TKIN time']:.2f} | {r.Result} | {target}={r[target]:,.2f}"
                        for _, r in pred_bad.iterrows()
                    ]
                    sel_idx = st.selectbox('알람 발송 대상 Wafer 선택', range(len(pred_bad)),
                                           format_func=lambda i: option_labels[i],
                                           key='discord_test_wafer_sel')
                    sel_row = pred_bad.iloc[sel_idx]
                    # 원본 test 데이터에서 해당 Wafer의 입력 Feature 추출
                    match = test[(test['LOT'] == sel_row['LOT']) & (test['WF'] == sel_row['WF']) & (test['TKIN time'] == sel_row['TKIN time'])]
                    sel_vals = match.iloc[0][features].to_dict() if not match.empty else None
                    b_row = limits.loc[limits.Target==target].iloc[0]
                    lo = None if pd.isna(b_row.Lower) else float(b_row.Lower)
                    hi = None if pd.isna(b_row.Upper) else float(b_row.Upper)
                    limit_str = format_limit_str(lo, hi, target)
                    unit = ' Å' if target == 'Depo_THK' else ''
                    guide = suggest_adjustments(result, values=sel_vals, train_df=train, target=target)
                    with st.expander('발송될 알람 내용 미리보기', expanded=False):
                        st.markdown(f"**시점:** {sel_row['TKIN time']:.2f} · **LOT / WF:** {sel_row['LOT']} / WF {int(sel_row['WF'])} · **유형:** {target}")
                        st.markdown(f"**Control Limit:** {limit_str} · **실제값:** {sel_row[target]:,.2f}{unit} (`{sel_row['Result']}`)")
                        st.markdown(guide)
                    if st.button('선택 Wafer Discord 알람 발송', type='primary', key='send_discord_test_btn'):
                        alarm_info = {
                            'time': f"{sel_row['TKIN time']:.2f}",
                            'lot': sel_row['LOT'],
                            'wf': int(sel_row['WF']),
                            'target': target,
                            'limit_str': limit_str,
                            'value_str': f"{sel_row[target]:,.2f}{unit} ({sel_row['Result']})",
                            'source': f"⑤ FDC Test ({result['best']})",
                            'guide': guide,
                        }
                        ok, msg = send_discord_alarm(discord_url, alarm_info)
                        (st.success if ok else st.warning)(msg)
            else:
                st.subheader('실제값 및 예측값')
                plot=detail.reset_index(drop=True)
                st.line_chart(plot[['Actual','Predicted']])
                st.subheader('잔차 (Actual − Predicted)')
                st.line_chart(plot[['Residual']])
                show=detail
            with st.expander('개별 Wafer 예측 결과'):
                st.dataframe(show,hide_index=True,use_container_width=True)
            st.download_button('Test 예측 결과 CSV',detail.to_csv(index=False).encode('utf-8-sig'),f'{task}_{target}_test.csv','text/csv')
            if not result['importance'].empty:
                st.subheader('선정 모델의 Feature 중요도')
                st.bar_chart(result['importance'].head(15).set_index('Feature'))
                st.caption('트리 중요도 또는 계수 절댓값이며 변수의 인과관계를 증명하지 않습니다.')
            else:
                st.caption('선정 모델은 자체 계수 또는 트리 중요도를 제공하지 않습니다.')
            st.warning('최종 Test 결과를 반복 확인하며 모델이나 Feature를 조정하면 평가 데이터 누수가 발생합니다. 변경 시 Validation 중심으로 비교하세요.')
