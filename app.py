"""Walmart 需求預測系統 — Streamlit UI（起始版）

本機執行：  streamlit run app.py
資料來源：  data/predictions.csv.gz（步驟 10：沿用步驟 9 三模型共同樣本）
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / 'data'
MODELS = {'LightGBM-Q': 'LGBM', 'STL+HW': 'HW', 'LSTM-Q': 'LSTM'}

st.set_page_config(page_title='Walmart 需求預測系統', page_icon='🛒', layout='wide')


@st.cache_data
def load_predictions():
    df = pd.read_csv(DATA / 'predictions.csv.gz', parse_dates=['Date'])
    return df.sort_values(['Store', 'Dept', 'Date'])


@st.cache_data
def load_optional(name):
    path = DATA / name
    return pd.read_csv(path) if path.exists() else None


pred = load_predictions()

# ── 側邊欄：篩選器 ──────────────────────────────────
st.sidebar.title('🛒 篩選條件')
xyz = st.sidebar.multiselect('XYZ 分群', ['X', 'Y', 'Z'], default=['X', 'Y', 'Z'])
pool = pred[pred['XYZ'].isin(xyz)] if xyz else pred
store = st.sidebar.selectbox('分店 Store', sorted(pool['Store'].unique()))
dept = st.sidebar.selectbox('部門 Dept', sorted(pool.loc[pool['Store'] == store, 'Dept'].unique()))
model = st.sidebar.radio('預測模型', list(MODELS))
sfx = MODELS[model]

series = pred[(pred['Store'] == store) & (pred['Dept'] == dept)]
group = series['XYZ'].iloc[0] if len(series) else '-'

# ── 標題與 KPI ──────────────────────────────────────
st.title('Walmart 需求預測系統')
st.caption(f'Store {store} · Dept {dept} · {group} 類需求 · 模型：{model}')

y = series['Weekly_Sales']
p10, p50, p90 = (series[f'P{q}_{sfx}'] for q in (10, 50, 90))
# LSTM 可能有部分週沒有預測（步驟 10 保留為空值），KPI 只算有預測的週
ok = p10.notna() & p50.notna() & p90.notna()
if not ok.all():
    st.warning(f'此序列有 {int((~ok).sum())} 週沒有 {model} 預測，KPI 只計算有預測的週。')
covered = ((y[ok] >= p10[ok]) & (y[ok] <= p90[ok])).mean() if ok.any() else float('nan')
rmse = (((y[ok] - p50[ok]) ** 2).mean()) ** 0.5 if ok.any() else float('nan')

c1, c2, c3, c4 = st.columns(4)
c1.metric('測試週數', f'{int(ok.sum())}')
c2.metric('平均實際週銷售', f'${y.mean():,.0f}')
c3.metric('P50 RMSE', f'${rmse:,.0f}')
c4.metric('P10–P90 覆蓋率', f'{covered:.0%}', help='理想值約 80%')

# ── 主圖：實際值 vs 預測區間 ────────────────────────
fig = go.Figure()
fig.add_trace(go.Scatter(x=series['Date'], y=p90, line=dict(width=0),
                         showlegend=False, hoverinfo='skip'))
fig.add_trace(go.Scatter(x=series['Date'], y=p10, fill='tonexty', line=dict(width=0),
                         fillcolor='rgba(31,119,180,0.18)', name='P10–P90 區間'))
fig.add_trace(go.Scatter(x=series['Date'], y=p50, name='P50 預測',
                         line=dict(color='#1f77b4', width=2)))
fig.add_trace(go.Scatter(x=series['Date'], y=y, name='實際銷售',
                         line=dict(color='#d62728', width=2)))
if 'IsHoliday' in series:
    hol = series[series['IsHoliday'].astype(bool)]
    fig.add_trace(go.Scatter(x=hol['Date'], y=hol['Weekly_Sales'], mode='markers',
                             name='節慶週', marker=dict(color='#ff7f0e', size=10, symbol='star')))
fig.update_layout(height=460, hovermode='x unified', yaxis_title='週銷售額（美元）',
                  margin=dict(l=10, r=10, t=30, b=10),
                  legend=dict(orientation='h', y=1.08))
st.plotly_chart(fig, use_container_width=True)

# ── 分頁：明細 / 模型比較 ───────────────────────────
tab1, tab2 = st.tabs(['📋 逐週預測明細', '📊 三模型評估'])
with tab1:
    table = series[['Date', 'Weekly_Sales', f'P10_{sfx}', f'P50_{sfx}', f'P90_{sfx}']].copy()
    table['Date'] = table['Date'].dt.date
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button('下載這條序列 CSV', table.to_csv(index=False).encode('utf-8-sig'),
                       file_name=f'store{store}_dept{dept}_{sfx}.csv')
with tab2:
    ev = load_optional('eval_results_with_lstm.csv')
    if ev is None:
        ev = load_optional('eval_results.csv')
    if ev is not None:
        st.subheader('三模型評估（步驟 9）')
        st.dataframe(ev, use_container_width=True, hide_index=True)
    else:
        st.info('data/ 資料夾中沒有評估結果 CSV。')
    mis = load_optional('mis80_comparison.csv')
    if mis is not None:
        st.subheader('80% 區間 MIS（越低越好）')
        st.dataframe(mis, use_container_width=True, hide_index=True)
    info_path = DATA / 'model_info.json'
    if info_path.exists():
        import json
        info = json.loads(info_path.read_text(encoding='utf-8'))
        th = info.get('xyz_thresholds', {})
        st.caption(f"XYZ 門檻：X ≤ {th.get('Q_LOW', 0):.3f} < Y ≤ {th.get('Q_HIGH', 0):.3f} < Z"
                   f"　｜　測試期起點：{info.get('test_start', '-')}"
                   f"　｜　分位數交叉依步驟 9 保留原值：{info.get('quantile_crossing_kept', {})}")
