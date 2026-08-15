"""AI 聚类分析页：K-Means 自动分组 + PCA 二维可视化 + 聚类画像。"""

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from core import find_amount_column, numeric_columns, to_numeric_safe

PLOTLY_TEMPLATE = "plotly_white"
CLUSTER_COLORS = px.colors.qualitative.Set2


def render(df: pd.DataFrame) -> None:
    st.header("🤖 AI 聚类分析")
    st.caption("用 K-Means 对数据自动分组，发现隐藏的客户 / 产品 / 销售结构")

    nums = numeric_columns(df)
    if len(nums) < 2:
        st.warning("数据中的数值列不足 2 个，无法进行聚类分析。请检查数据或改用示例数据。")
        return

    with st.sidebar:
        st.subheader("⚙️ 聚类参数")
        features = st.multiselect(
            "聚类特征（数值列）",
            nums,
            default=nums[: min(4, len(nums))],
            help="参与聚类的数值列，建议 2–4 个",
        )
        n_clusters = st.slider("聚类数量 K", 2, 8, 3)
        run = st.button("开始聚类", type="primary", width="stretch")

    if not features:
        st.info("请先在左侧至少选择一个聚类特征。")
        return

    # 准备数据：仅保留参与聚类的列，丢弃缺失行
    X = df[features].apply(to_numeric_safe).dropna()
    if len(X) < n_clusters * 2:
        st.warning(f"有效样本仅 {len(X)} 行，不足以分成 {n_clusters} 类，请减少 K 或补充数据。")
        return

    scaled = StandardScaler().fit_transform(X)

    if run:
        with st.spinner("正在聚类…"):
            km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
            labels = km.fit_predict(scaled)
    else:
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        labels = km.fit_predict(scaled)

    sil = silhouette_score(scaled, labels)

    # 组装结果
    clustered = df.loc[X.index].copy()
    clustered["聚类"] = [f"聚类 {i}" for i in labels]

    # 按规模从大到小重排类名，便于阅读
    order = clustered.groupby("聚类").size().sort_values(ascending=False).index.tolist()
    rename = {old: f"聚类 {i}" for i, old in enumerate(order)}
    clustered["聚类"] = clustered["聚类"].map(rename)

    # ---- 指标卡 ----
    m1, m2, m3 = st.columns(3)
    m1.metric("参与聚类的样本", f"{len(clustered):,}")
    m2.metric("聚类数量 K", n_clusters)
    m3.metric("轮廓系数（越大越紧凑）", f"{sil:.3f}",
              help="取值范围 [-1, 1]，越接近 1 说明类内越紧凑、类间越分离")

    # ---- 聚类分布 ----
    st.subheader("🧩 聚类分布")
    counts = clustered["聚类"].value_counts().rename_axis("聚类").reset_index(name="样本数")
    counts["占比"] = (counts["样本数"] / counts["样本数"].sum() * 100).round(1)
    fig = px.bar(counts, x="聚类", y="样本数", text="占比", color="聚类",
                 color_discrete_sequence=CLUSTER_COLORS, template=PLOTLY_TEMPLATE,
                 labels={"样本数": "样本数", "占比": "占比%"})
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
    st.plotly_chart(fig, width="stretch")

    # ---- PCA 二维散点 ----
    st.subheader("🌌 聚类可视化（PCA 降维到二维）")
    pca = PCA(n_components=2, random_state=42).fit_transform(scaled)
    viz = clustered.copy()
    viz["PC1"], viz["PC2"] = pca[:, 0], pca[:, 1]

    amount_col = find_amount_column(clustered)
    hover = features + ([amount_col] if amount_col else [])
    fig = px.scatter(viz, x="PC1", y="PC2", color="聚类",
                     color_discrete_sequence=CLUSTER_COLORS,
                     hover_data=hover, template=PLOTLY_TEMPLATE,
                     labels={"PC1": "第一主成分", "PC2": "第二主成分"})
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")

    # ---- 聚类画像 ----
    st.subheader("📊 聚类画像（各类均值）")
    profile = clustered.groupby("聚类")[features].mean().round(2)
    profile.insert(0, "样本数", clustered.groupby("聚类").size())
    profile["销售额占比%"] = (
        clustered.groupby("聚类")[amount_col].sum() / clustered[amount_col].sum() * 100
    ).round(1) if amount_col else None
    st.dataframe(profile, width="stretch")

    # ---- 规则化 AI 解读 ----
    st.subheader("💡 聚类解读")
    _render_insights(clustered, features, amount_col)

    # ---- 下载 ----
    st.download_button(
        "⬇️ 下载带聚类标签的数据 (CSV)",
        clustered.to_csv(index=False).encode("utf-8-sig"),
        file_name="聚类结果.csv",
        mime="text/csv",
    )


def _render_insights(clustered: pd.DataFrame, features: list, amount_col: str | None) -> None:
    """基于聚类结果生成简单的规则化解读。"""
    bullets = []
    counts = clustered["聚类"].value_counts()
    largest = counts.idxmax()
    smallest = counts.idxmin()
    bullets.append(
        f"• **{largest}** 样本最多（{counts[largest]:,} 个，占 {counts[largest] / len(clustered) * 100:.1f}%），"
        f"**{smallest}** 最少（{counts[smallest]:,} 个）。"
    )

    if amount_col:
        by_amt = clustered.groupby("聚类")[amount_col].sum().sort_values(ascending=False)
        top, low = by_amt.index[0], by_amt.index[-1]
        bullets.append(
            f"• 按销售额看，**{top}** 贡献最高（¥{by_amt[top] / 1e4:,.1f} 万），"
            f"**{low}** 最低（¥{by_amt[low] / 1e4:,.1f} 万）。"
        )

    # 找出最能区分各类的特征（类间均值极差最大者）
    profile = clustered.groupby("聚类")[features].mean()
    spread = profile.max() - profile.min()
    key_feature = spread.idxmax()
    best_cluster = profile[key_feature].idxmax()
    bullets.append(
        f"• 区分度最高的特征是 **{key_feature}**：**{best_cluster}** 均值最高（{profile[key_feature].max():,.1f}）。"
    )
    st.markdown("\n\n".join(bullets))
