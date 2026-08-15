"""数据概览页：核心经营指标 + 整体图表。"""

import pandas as pd
import plotly.express as px
import streamlit as st

from core import find_amount_column, find_date_column, to_numeric_safe

PLOTLY_TEMPLATE = "plotly_white"


def _filter_view(df: pd.DataFrame):
    """在侧边栏提供区域 / 销售员 / 日期范围筛选，返回过滤后的视图。"""
    with st.sidebar:
        st.subheader("🔍 筛选")

        regions = sorted(df["区域"].dropna().unique().tolist()) if "区域" in df.columns else []
        f_region = st.multiselect("区域", regions, default=regions) if regions else []

        salespeople = sorted(df["销售员"].dropna().unique().tolist()) if "销售员" in df.columns else []
        f_salesperson = st.multiselect("销售员", salespeople, default=salespeople) if salespeople else []

    view = df.copy()
    if f_region:
        view = view[view["区域"].isin(f_region)]
    if f_salesperson:
        view = view[view["销售员"].isin(f_salesperson)]

    date_col = find_date_column(view)
    if date_col is not None:
        try:
            dates = pd.to_datetime(view[date_col], errors="coerce")
            view = view.assign(_日期=dates).dropna(subset=["_日期"])
            valid = view["_日期"]
            if len(valid) and valid.min() != valid.max():
                with st.sidebar:
                    start, end = st.date_input(
                        "日期范围",
                        value=(valid.min().date(), valid.max().date()),
                        min_value=valid.min().date(),
                        max_value=valid.max().date(),
                    )
                if start and end:
                    view = view[(view["_日期"] >= pd.Timestamp(start)) & (view["_日期"] <= pd.Timestamp(end))]
        except (TypeError, ValueError):
            pass
    return view


def render(df: pd.DataFrame) -> None:
    st.header("📋 数据概览")
    st.caption("核心经营指标与整体结构一览（可在左侧筛选）")

    view = _filter_view(df)

    amount_col = find_amount_column(view)
    if amount_col is None:
        nums = view.select_dtypes("number").columns
        amount_col = nums[0] if len(nums) else None

    if amount_col is None or view.empty:
        st.warning("数据中没有可识别的金额列，无法展示指标。请检查列名或改用示例数据。")
        return

    amounts = to_numeric_safe(view[amount_col]).fillna(0)
    total = float(amounts.sum())
    orders = int(len(view))
    aov = total / orders if orders else 0.0

    # 环比（最近一个月 vs 上一个月）
    mom_pct = None
    if "_日期" in view.columns:
        monthly = view.assign(_月=view["_日期"].dt.to_period("M")).groupby("_月")[amount_col].sum()
        if len(monthly) >= 2:
            last, prev = monthly.iloc[-1], monthly.iloc[-2]
            if prev:
                mom_pct = (float(last) - float(prev)) / float(prev) * 100

    # ---- 核心指标卡 ----
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("总销售额", f"{total / 1e4:,.1f} 万", help="筛选范围内销售额合计（万元）")
    k2.metric("订单数", f"{orders:,}")
    k3.metric("客单价", f"¥{aov:,.0f}", help="总销售额 ÷ 订单数")
    if mom_pct is not None:
        k4.metric("环比（近一月）", f"{mom_pct:+.1f}%", delta=f"{mom_pct:+.1f}%", delta_color="normal")
    else:
        k4.metric("环比（近一月）", "—", help="需要日期列，且至少有两个月的汇总数据")

    # ---- 图表：月度趋势 + 区域占比 ----
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("📈 月度销售趋势")
        if "_日期" in view.columns:
            monthly = (
                view.assign(_月=view["_日期"].dt.to_period("M"))
                .groupby("_月")[amount_col]
                .sum()
                .reset_index()
            )
            monthly["_月"] = monthly["_月"].astype(str)
            fig = px.bar(monthly, x="_月", y=amount_col, template=PLOTLY_TEMPLATE,
                         labels={"_月": "月份", amount_col: "销售额"})
            fig.add_scatter(x=monthly["_月"], y=monthly[amount_col], mode="lines+markers",
                            name="趋势", line=dict(color="#7C4DFF", width=3))
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("数据中未识别到日期列，无法绘制趋势图。")

    with c2:
        st.subheader("🍩 区域销售额占比")
        if "区域" in view.columns:
            region_sum = view.groupby("区域")[amount_col].sum().reset_index()
            fig = px.pie(region_sum, names="区域", values=amount_col, hole=0.4,
                         template=PLOTLY_TEMPLATE)
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("数据中无「区域」列。")

    # ---- 图表：Top 销售员 + 热销产品 ----
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("🏆 Top 10 销售员")
        if "销售员" in view.columns:
            top = view.groupby("销售员")[amount_col].sum().sort_values(ascending=False).head(10).reset_index()
            fig = px.bar(top, x=amount_col, y="销售员", orientation="h", template=PLOTLY_TEMPLATE,
                         labels={amount_col: "销售额", "销售员": ""})
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("数据中无「销售员」列。")

    with c4:
        st.subheader("🔥 热销产品 Top 8")
        if "产品" in view.columns:
            top = view.groupby("产品")[amount_col].sum().sort_values(ascending=False).head(8).reset_index()
            fig = px.bar(top, x="产品", y=amount_col, template=PLOTLY_TEMPLATE,
                         labels={"产品": "", amount_col: "销售额"})
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("数据中无「产品」列。")

    # ---- 数据明细 ----
    with st.expander("查看数据明细"):
        st.dataframe(view, width="stretch", height=320)
        st.download_button(
            "⬇️ 下载筛选后的数据 (CSV)",
            view.to_csv(index=False).encode("utf-8-sig"),
            file_name="销售数据_筛选.csv",
            mime="text/csv",
        )
