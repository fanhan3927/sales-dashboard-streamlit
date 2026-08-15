"""AI 预测分析页：基于历史销量的趋势预测（线性 / 二次回归 + 置信区间）。"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression

from core import find_amount_column, find_date_column, to_numeric_safe

PLOTLY_TEMPLATE = "plotly_white"
COLOR_ACTUAL = "#1F77B4"
COLOR_FORECAST = "#D62728"
COLOR_BAND = "rgba(214, 39, 40, 0.15)"


def render(df: pd.DataFrame) -> None:
    st.header("🔮 AI 预测分析")
    st.caption("基于历史销售数据，用回归模型预测未来走势（含置信区间）")

    date_col = find_date_column(df)
    amount_col = find_amount_column(df)
    if date_col is None or amount_col is None:
        st.warning("数据中缺少「日期」或「销售额」列，无法进行预测。请检查字段名或改用示例数据。")
        return

    with st.sidebar:
        st.subheader("🔮 预测参数")
        freq = st.selectbox("统计粒度", options=["月", "周"], index=0)
        horizon = st.slider("预测期数", 1, 12, 3, help="向前预测多少个统计周期")
        degree = st.selectbox("趋势模型", options=["线性", "二次"], index=0,
                              help="线性：恒定增速；二次：增速本身也在变化")

    # ---- 按周期聚合销售额 ----
    rule = "ME" if freq == "月" else "W"
    dates = pd.to_datetime(df[date_col], errors="coerce")
    amounts = to_numeric_safe(df[amount_col]).fillna(0)
    series = pd.Series(amounts.values, index=dates).sort_index()
    agg = series.resample(rule).sum().dropna()

    if len(agg) < 3:
        st.warning(f"按「{freq}」聚合后仅有 {len(agg)} 个周期，样本太少无法建模。请切换为更细的粒度或补充数据。")
        return

    # ---- 构建特征并训练 ----
    n = len(agg)
    t = np.arange(n, dtype=float) / max(n - 1, 1)  # 归一化到 [0,1]，数值更稳定
    if degree == "二次":
        X = np.column_stack([t, t ** 2])
    else:
        X = t.reshape(-1, 1)

    model = LinearRegression()
    model.fit(X, agg.values)
    fitted = model.predict(X)

    resid = agg.values - fitted
    sigma = float(resid.std(ddof=1)) if len(resid) > 1 else 0.0
    band = 1.96 * sigma  # 95% 置信区间

    # ---- 预测未来 ----
    t_future = np.arange(n, n + horizon, dtype=float) / max(n - 1, 1)
    if degree == "二次":
        X_future = np.column_stack([t_future, t_future ** 2])
    else:
        X_future = t_future.reshape(-1, 1)
    y_future = model.predict(X_future)

    # 未来时间轴（按聚合粒度顺延）
    last_date = agg.index.max()
    future_idx = pd.date_range(
        start=last_date + pd.Timedelta(days=1), periods=horizon, freq=rule
    )

    # ---- 绘图 ----
    st.subheader("📉 历史走势与预测")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=agg.index, y=agg.values, mode="lines+markers", name="历史实际",
        line=dict(color=COLOR_ACTUAL, width=2.5),
    ))
    fig.add_trace(go.Scatter(
        x=future_idx, y=y_future, mode="lines+markers", name="预测值",
        line=dict(color=COLOR_FORECAST, width=2.5, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=list(future_idx) + list(future_idx[::-1]),
        y=list(y_future + band) + list((y_future - band)[::-1]),
        fill="toself", fillcolor=COLOR_BAND, line=dict(width=0),
        name="95% 置信区间", hoverinfo="skip",
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=460, margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title=f"时间（{freq}）", yaxis_title="销售额",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, width="stretch")

    # ---- 关键结论 ----
    st.subheader("📌 预测结论")
    unit = "个月" if freq == "月" else "周"
    mean_actual = float(agg.mean())
    slope_pct = 0.0
    if degree == "二次":
        slope = model.coef_[0] + 2 * model.coef_[1] * t[-1]  # 末端瞬时斜率
    else:
        slope = model.coef_[0]
    slope_pct = slope / max(n - 1, 1) / mean_actual * 100 if mean_actual else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric(f"下一期预测（{freq}）", f"¥{y_future[0] / 1e4:,.2f} 万")
    c2.metric("预测期合计", f"¥{y_future.sum() / 1e4:,.2f} 万")
    c3.metric("周期增速（模型）", f"{slope_pct:+.2f}% / {unit}",
              delta=f"{slope_pct:+.2f}%", delta_color="normal")

    direction = "上行" if y_future[-1] >= y_future[0] else "下行"
    st.info(
        f"模型判断未来 {horizon} {unit} 整体呈 **{direction}** 趋势；"
        f"该结论基于 {'二次' if degree == '二次' else '线性'}回归拟合历史 {n} 个{freq}周期，"
        f"未考虑促销、节假日、外部环境等变量，仅供参考。"
    )

    # ---- 预测明细表 ----
    st.subheader("🗓️ 预测明细")
    forecast_df = pd.DataFrame(
        {
            "期数": [f"第 {i + 1} {unit}" for i in range(horizon)],
            "日期": future_idx.strftime("%Y-%m-%d"),
            "预测销售额": y_future.round(0),
            "95% 下限": (y_future - band).round(0),
            "95% 上限": (y_future + band).round(0),
        }
    )
    st.dataframe(forecast_df, width="stretch", hide_index=True)
    st.download_button(
        "⬇️ 下载预测明细 (CSV)",
        forecast_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="销售预测.csv",
        mime="text/csv",
    )
