"""数据加载与公共工具函数。"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st


def _demo_data() -> pd.DataFrame:
    """生成 24 个月、约 4000 行的销售明细示例数据（固定随机种子，结果可复现）。

    数据带整体上行趋势 + 年度季节波动，便于演示趋势预测。
    """
    rng = np.random.default_rng(42)
    salespeople = ["张伟", "王芳", "李娜", "刘强", "陈静", "杨磊"]
    products = {
        "智能手表": 899,
        "无线耳机": 499,
        "蓝牙音箱": 299,
        "运动手环": 199,
        "移动电源": 129,
    }
    regions = ["华东", "华南", "华北", "西南", "东北"]

    n = 4000
    start = date(2023, 1, 1)
    day_idx = rng.integers(0, 730, size=n)  # 0..729 天
    dates = [start + timedelta(days=int(i)) for i in day_idx]
    salesperson = rng.choice(salespeople, size=n)
    product = rng.choice(list(products), size=n)
    region = rng.choice(regions, size=n)
    qty = rng.integers(1, 11, size=n)

    price = np.array([products[p] for p in product])
    trend = 1 + 0.55 * (day_idx / 729.0)  # 整体上行趋势
    seasonal = 1 + 0.18 * np.sin(day_idx / 365.0 * 2 * np.pi + 1.2)  # 年度季节波动
    amount = (price * qty * trend * seasonal * rng.uniform(0.85, 1.15, size=n)).round(0)

    df = pd.DataFrame(
        {
            "日期": pd.to_datetime(dates),
            "销售员": salesperson,
            "产品": product,
            "区域": region,
            "数量": qty,
            "销售额": amount.astype(float),
        }
    )
    return df.sort_values("日期").reset_index(drop=True)


def _read_upload(uploaded) -> pd.DataFrame:
    """解析上传的 Excel / CSV 文件。"""
    name = uploaded.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded)
    return pd.read_excel(uploaded)


def load_data(uploaded) -> pd.DataFrame:
    """优先使用用户上传的数据；否则回退到内置示例数据。"""
    if uploaded is not None:
        try:
            df = _read_upload(uploaded)
            st.success(f"✅ 已加载「{uploaded.name}」：{len(df):,} 行 × {df.shape[1]} 列")
            return df
        except Exception as exc:  # noqa: BLE001
            st.error(f"❌ 文件解析失败：{exc}。已回退到内置示例数据。")
    df = _demo_data()
    st.info("ℹ️ 当前使用内置示例数据（24 个月约 4000 行销售明细），可在侧边栏切换到「上传文件」。")
    return df


# ---------- 列名自动识别 ----------

def find_column(df: pd.DataFrame, candidates) -> str | None:
    """按候选关键词列表查找列名（子串匹配，忽略大小写），返回第一个命中。"""
    for col in df.columns:
        s = str(col)
        if any(key.lower() in s.lower() for key in candidates):
            return col
    return None


def find_date_column(df: pd.DataFrame) -> str | None:
    return find_column(df, ["日期", "时间", "date", "time"])


def find_amount_column(df: pd.DataFrame) -> str | None:
    return find_column(df, ["销售额", "金额", "成交额", "sales", "amount"])


def numeric_columns(df: pd.DataFrame) -> list:
    """返回所有数值型列名。"""
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def to_numeric_safe(series: pd.Series) -> pd.Series:
    """把列安全转为数值：容忍千分位逗号、货币符号等文本格式。"""
    s = series
    if not pd.api.types.is_numeric_dtype(s):
        s = s.astype(str).str.replace(",", "", regex=False)
        s = s.str.replace("¥", "", regex=False).str.replace("￥", "", regex=False)
        s = s.str.strip()
    return pd.to_numeric(s, errors="coerce")
