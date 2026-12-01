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

def calc_metrics(y, p10, p50, p90, alpha=0.20):
    """與步驟 9 相同的公式：
    MAPE 排除實際週銷售 < $100 的週；MIS80 = 平均[(U−L) + 10×max(L−y,0) + 10×max(y−U,0)]"""
    ok = p10.notna() & p50.notna() & p90.notna()
    y, p10, p50, p90 = y[ok], p10[ok], p50[ok], p90[ok]
    if len(y) == 0:
        return dict(N=0, MAE=float('nan'), RMSE=float('nan'), MAPE=float('nan'),
                    MIS80=float('nan'), Coverage=float('nan'), Width=float('nan'))
    err = y - p50
    m = y >= 100
    width = p90 - p10
    score = width + (2 / alpha) * (p10 - y).clip(lower=0) + (2 / alpha) * (y - p90).clip(lower=0)
    return dict(
        N=int(len(y)),
        MAE=err.abs().mean(),
        RMSE=(err ** 2).mean() ** 0.5,
        MAPE=(err[m] / y[m]).abs().mean() if m.any() else float('nan'),
        MIS80=score.mean(),
        Coverage=((y >= p10) & (y <= p90)).mean(),
        Width=width.mean(),
    )


def fmt_money(v):
    return '—' if pd.isna(v) else f'${v:,.0f}'


def fmt_pct(v):
    return '—' if pd.isna(v) else f'{v:.1%}'


y = series['Weekly_Sales']
p10, p50, p90 = (series[f'P{q}_{sfx}'] for q in (10, 50, 90))
k = calc_metrics(y, p10, p50, p90)
if k['N'] < len(series):
    st.warning(f'此序列有 {len(series) - k["N"]} 週沒有 {model} 預測，指標只計算有預測的週。')

c1, c2, c3, c4 = st.columns(4)
c1.metric('測試週數', f"{k['N']}")
c2.metric('平均實際週銷售', fmt_money(y.mean()))
c3.metric('P10–P90 覆蓋率', fmt_pct(k['Coverage']), help='理想值約 80%')
c4.metric('平均區間寬度', fmt_money(k['Width']), help='P90 − P10 的平均；越窄代表預測越有把握')

c5, c6, c7, c8 = st.columns(4)
c5.metric('P50 MAE', fmt_money(k['MAE']), help='平均絕對誤差，越低越好')
c6.metric('P50 RMSE', fmt_money(k['RMSE']), help='均方根誤差，對大誤差較敏感，越低越好')
c7.metric('P50 MAPE', fmt_pct(k['MAPE']), help='平均絕對百分比誤差；與步驟 9 相同，排除實際週銷售 < $100 的週')
c8.metric('MIS80', fmt_money(k['MIS80']),
          help='80% 區間平均區間分數 = 區間寬度 + 落在區間外的懲罰（×10），越低越好')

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

# ── 此序列三模型指標比較 ────────────────────────────
st.subheader(f'此序列三模型比較（Store {store} · Dept {dept}）')
rows = []
for name, s in MODELS.items():
    r = calc_metrics(y, series[f'P10_{s}'], series[f'P50_{s}'], series[f'P90_{s}'])
    rows.append({'模型': name, '週數': r['N'], 'MAE': r['MAE'], 'RMSE': r['RMSE'],
                 'MAPE': r['MAPE'], 'MIS80': r['MIS80'],
                 '覆蓋率': r['Coverage'], '平均區間寬度': r['Width']})
cmp = pd.DataFrame(rows)
best = {c: cmp.loc[cmp[c].idxmin(), '模型'] for c in ['MAE', 'RMSE', 'MAPE', 'MIS80']
        if cmp[c].notna().any()}
show = cmp.copy()
for c in ['MAE', 'RMSE', 'MIS80', '平均區間寬度']:
    show[c] = cmp[c].map(fmt_money)
for c in ['MAPE', '覆蓋率']:
    show[c] = cmp[c].map(fmt_pct)
for c, m in best.items():                      # 每個指標最低的模型加上 🏆
    i = cmp.index[cmp['模型'] == m][0]
    show.loc[i, c] = f'🏆 {show.loc[i, c]}'
st.dataframe(show, use_container_width=True, hide_index=True)
st.caption('🏆 = 該指標在此序列表現最佳（MAE、RMSE、MAPE、MIS80 皆為越低越好）；'
           '覆蓋率以接近 80% 為佳，需搭配區間寬度判讀。')

# ── 分頁：明細 / 模型比較 ───────────────────────────
tab1, tab2 = st.tabs(['📋 逐週預測明細', '📊 三模型評估（全體，步驟 9）'])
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
