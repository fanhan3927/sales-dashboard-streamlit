"""销售业绩 AI 分析平台 · Streamlit 入口

侧边栏内置下拉菜单（selectbox），在三个功能之间切换：
    - 数据概览：核心指标与整体图表
    - AI 聚类分析：K-Means 自动分组 + PCA 可视化
    - AI 预测分析：基于历史销量的趋势预测

运行方式：
    streamlit run app.py
"""

import streamlit as st

from core import load_data
from views import clustering, forecast, overview

# ---------- 页面基础配置 ----------
st.set_page_config(
    page_title="销售业绩 AI 分析平台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- 侧边栏：功能导航 ----------
with st.sidebar:
    st.title("📊 销售业绩分析")
    st.caption("上传 Excel，AI 自动整理、聚类与预测")

    # 核心：下拉菜单切换功能
    page = st.selectbox(
        "功能导航",
        options=["数据概览", "AI聚类分析", "AI预测分析"],
        help="在下拉菜单中选择要查看的功能页面",
    )

    st.divider()

    # 数据来源
    data_source = st.radio(
        "数据来源",
        options=["示例数据", "上传文件"],
        help="「示例数据」内置 24 个月销售明细，开箱即用；「上传文件」支持 .xlsx / .csv",
    )
    uploaded_file = None
    if data_source == "上传文件":
        uploaded_file = st.file_uploader(
            "上传 Excel / CSV",
            type=["xlsx", "xls", "csv"],
            help="建议包含「日期 / 销售额」列；可含 销售员 / 产品 / 区域 / 数量 等列",
        )

    st.divider()
    st.caption("v0.1.0 · Streamlit 演示")

# ---------- 加载数据（上传优先，否则使用示例数据） ----------
df = load_data(uploaded_file)

# ---------- 页面路由 ----------
if page == "数据概览":
    overview.render(df)
elif page == "AI聚类分析":
    clustering.render(df)
elif page == "AI预测分析":
    forecast.render(df)
