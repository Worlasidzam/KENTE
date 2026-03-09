import io
import os
import base64

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import networkx as nx
import plotly.graph_objects as go

from sklearn.covariance import graphical_lasso, GraphicalLassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from pyvis.network import Network
import streamlit.components.v1 as components


# -------------------------------------------------
# HELPERS
# -------------------------------------------------

def role_from_shift(val: float) -> str:
    a = abs(val)
    if a >= 0.60:
        return "High"
    if a >= 0.30:
        return "Medium"
    return "Low"


def consistency_from_shift_vector(shift_vec: np.ndarray) -> int:
    total = float(np.sum(np.abs(shift_vec)))
    score = int(round(100 * np.exp(-0.35 * max(0, total - 1.0))))
    return max(35, min(98, score))


def top_shift_table(variable_names, shift_vec, top_n=5, exclude_idx=None):
    items = []
    for i, v in enumerate(variable_names):
        if exclude_idx is not None and i == exclude_idx:
            continue
        items.append((v, float(shift_vec[i])))
    items.sort(key=lambda x: abs(x[1]), reverse=True)
    items = items[:top_n]
    return pd.DataFrame(
        {
            "Variable": [x[0] for x in items],
            "Expected Shift (std)": [round(x[1], 3) for x in items],
            "Relative Importance": [role_from_shift(x[1]) for x in items],
        }
    )


def scenario_explanation(title, target_var, shift_val, top_df):
    if top_df.empty:
        return (
            f"This {title.lower()} suggests that {target_var} can shift with limited "
            f"adjustment in the rest of the system."
        )
    mover = top_df.iloc[0]["Variable"]
    mover_shift = top_df.iloc[0]["Expected Shift (std)"]
    direction = "increase" if shift_val >= 0 else "decrease"
    return (
        f"This {title.lower()} suggests that a {direction} in {target_var} is most "
        f"consistent with accompanying movement in {mover} ({mover_shift:+.3f} std)."
    )


# -------------------------------------------------
# PAGE SETUP
# -------------------------------------------------

st.set_page_config(page_title="KENTE", layout="wide")

# -------------------------------------------------
# HERO HEADER
# -------------------------------------------------

banner_path = "kente_banner.png"

if os.path.exists(banner_path):
    with open(banner_path, "rb") as f:
        banner_base64 = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        .hero-wrap {{
            display: flex;
            align-items: stretch;
            gap: 18px;
            margin-bottom: 18px;
        }}
        .hero-text {{
            flex: 1.4;
            background: white;
            border: 1px solid rgba(0,0,0,0.08);
            border-radius: 18px;
            padding: 32px 30px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.04);
        }}
        .hero-image {{
            flex: 1;
            min-height: 220px;
            border-radius: 18px;
            background-image: url("data:image/png;base64,{banner_base64}");
            background-size: cover;
            background-position: center;
            border: 1px solid rgba(0,0,0,0.08);
            box-shadow: 0 2px 10px rgba(0,0,0,0.04);
        }}
        .hero-title {{
            font-size: 3rem;
            font-weight: 800;
            margin: 0 0 10px 0;
            letter-spacing: 0.02em;
        }}
        .hero-subtitle {{
            font-size: 1.05rem;
            margin: 0 0 10px 0;
            line-height: 1.5;
        }}
        .hero-caption {{
            font-size: 0.95rem;
            color: #444;
            margin: 0;
            line-height: 1.5;
        }}
        @media (max-width: 900px) {{
            .hero-wrap {{
                flex-direction: column;
            }}
            .hero-image {{
                min-height: 180px;
            }}
        }}
        </style>

        <div class="hero-wrap">
            <div class="hero-text">
                <div class="hero-title">KENTE</div>
                <p class="hero-subtitle">
                    See your dataset more clearly before you act on it.
                    KENTE brings together structural analysis, clustering,
                    and relationship discovery to help you understand data
                    before modeling, inference, or decision-making.
                </p>
                <p class="hero-caption">
                    KENTE integrates correlation analysis, sparse graphical modeling,
                    dimensionality reduction, clustering, and stability selection
                    to improve interpretability during exploratory data analysis.
                </p>
            </div>
            <div class="hero-image"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.title("KENTE")
    st.write(
        "See your dataset more clearly before you act on it. "
        "KENTE brings together structural analysis, clustering, and relationship discovery "
        "to help you understand data before modeling, inference, or decision-making."
    )
    st.caption(
        "KENTE integrates correlation analysis, sparse graphical modeling, dimensionality reduction, clustering, "
        "and stability selection to improve interpretability during exploratory data analysis."
    )

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    with st.container(border=True):
        st.subheader("Dataset Preview")
        st.dataframe(df.head())

    st.header("Main Exploration View")
    st.divider()

    # -------------------------------------------------
    # 1. DATASET OVERVIEW
    # -------------------------------------------------

    with st.container(border=True):
        st.subheader("1. Dataset Overview")

        numeric_df = df.select_dtypes(include=np.number)

        rows, cols = df.shape
        n_numeric = numeric_df.shape[1]
        missing_total = int(df.isna().sum().sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", rows)
        c2.metric("Columns", cols)
        c3.metric("Numeric Variables", n_numeric)
        c4.metric("Missing Values", missing_total)

        with st.expander("Open missing value details"):
            st.dataframe(
                df.isna()
                .sum()
                .reset_index()
                .rename(columns={"index": "Column", 0: "Missing Count"})
            )

    if n_numeric < 2:
        st.warning("KENTE needs at least two numeric columns.")
        st.stop()

    selected_columns = st.multiselect(
        "Select variables for feature analysis",
        list(numeric_df.columns),
        default=list(numeric_df.columns[: min(6, len(numeric_df.columns))]),
    )

    if len(selected_columns) < 2:
        st.info("Select at least two variables.")
        st.stop()

    data = numeric_df[selected_columns].dropna()

    if data.shape[0] < 3:
        st.warning("Not enough complete rows after removing missing values.")
        st.stop()

    scaler = StandardScaler()
    X = scaler.fit_transform(data)
    variables = list(data.columns)

    st.divider()

    # -------------------------------------------------
    # UNDERSTANDING THE ANALYSIS
    # -------------------------------------------------

    with st.container(border=True):
        st.subheader("Understanding the Analysis")

        st.markdown(
            """
KENTE brings together several classical ideas from statistics and machine learning, each offering a different lens for understanding dataset structure. Here is a brief overview of what each lens reveals and why it matters.

**Correlation** measures whether two variables tend to move together. It is one of the most common starting points in exploratory data analysis. However, correlation can be misleading. Two variables may appear strongly related simply because both depend on a third variable. Correlation tells you what moves together, but not why.

**Conditional dependence** addresses this limitation. Drawing from the classical framework of Gaussian graphical models, KENTE uses the **precision matrix** (the inverse of the covariance matrix) to identify relationships that persist after accounting for every other variable. A non-zero entry in the precision matrix means two variables are directly connected, not just correlated through intermediaries. This is the foundation of structural recovery in graphical models.

**Why sparsity is necessary.** In practice, the sample covariance matrix is often poorly conditioned or singular, especially when the number of variables approaches the number of observations. When this happens, the inverse does not exist and the precision matrix cannot be computed directly. The graphical lasso applies regularization to enforce sparsity, which ensures the inverse exists and produces a cleaner, more interpretable dependency structure. However, a small regularization parameter (lambda) produces a dense graph that can mask truly important relationships by burying them among weak or spurious edges. A large lambda removes weaker edges and reveals only the strongest direct dependencies. Choosing the right lambda is a crucial problem in classical Gaussian graphical model estimation.

**How KENTE approaches lambda selection.** KENTE provides two principled tools. **Cross-validation (CV)** fits the graphical lasso across a range of lambda values and selects the one that best generalizes to held-out data, giving a data-driven starting point. **Stability selection** repeatedly fits the model on random subsamples and tracks how often each edge appears, helping identify which relationships are robust rather than artifacts of a particular sample. The lambda slider allows direct manual exploration, while CV and stability selection provide guidance.

**Principal Component Analysis (PCA)** reduces a high-dimensional dataset to its most informative directions. By projecting observations onto principal components, KENTE reveals how rows cluster and separate in reduced space. This helps identify subgroups, regimes, or outliers that may not be visible in the original feature space.

**Clustering** complements PCA by assigning observations to groups based on their similarity across all selected variables. KENTE uses K-Means clustering in standardized space, so that each cluster represents a group of rows with similar profiles. Together, PCA and clustering provide a view of structure among observations, while the dependency network provides a view of structure among variables.

Each of these methods has limitations on its own. Correlation misses conditional structure. Conditional dependence assumes linearity and normality. PCA captures variance but not necessarily meaningful groupings. Clustering depends on the choice of K. KENTE combines these lenses so that insights from one can inform and check insights from another.
"""
        )

    st.divider()

    # -------------------------------------------------
    # 2. DATASET TYPE INFERENCE
    # -------------------------------------------------

    with st.container(border=True):
        st.subheader("2. Dataset Type Inference")

        numeric_cols = df.select_dtypes(include=["number"]).columns
        non_numeric_cols = df.select_dtypes(exclude=["number"]).columns

        task_guess = "Unknown"
        reason = ""
        target_candidate = None

        if len(non_numeric_cols) == 1 and df[non_numeric_cols[0]].nunique() < 15:
            task_guess = "Classification"
            reason = f"Column '{non_numeric_cols[0]}' appears categorical."
            target_candidate = non_numeric_cols[0]

        elif len(numeric_cols) > 0:
            unique_counts = df[numeric_cols].nunique()
            small_unique = unique_counts[unique_counts < 20]

            if len(small_unique) > 0:
                task_guess = "Possibly Classification"
                reason = "Some numeric columns contain small discrete values."
                target_candidate = small_unique.index[0]
            else:
                task_guess = "Regression / Continuous Modeling"
                reason = "Most variables appear continuous."

        else:
            task_guess = "Unsupervised Exploration"
            reason = "No obvious target variable detected."

        st.write(f"**Detected Type:** {task_guess}")
        st.write(f"**Reason:** {reason}")

    st.divider()

    # -------------------------------------------------
    # 3. CORRELATION OVERVIEW
    # -------------------------------------------------

    corr = data.corr()

    corr_pairs = corr.abs().unstack().reset_index()
    corr_pairs.columns = ["Var1", "Var2", "Correlation"]
    corr_pairs = corr_pairs[corr_pairs["Var1"] != corr_pairs["Var2"]]
    corr_pairs["Pair"] = corr_pairs.apply(
        lambda r: tuple(sorted((r["Var1"], r["Var2"]))), axis=1
    )
    corr_pairs = corr_pairs.drop_duplicates(subset="Pair").drop(columns="Pair")
    corr_pairs = corr_pairs.sort_values("Correlation", ascending=False)

    top_corr = corr_pairs.head(10)

    redundant_variables = set()
    high_corr_pairs = 0

    for i in range(len(variables)):
        for j in range(i + 1, len(variables)):
            corr_val = abs(corr.iloc[i, j])

            if corr_val >= 0.70:
                high_corr_pairs += 1

            if corr_val > 0.90:
                redundant_variables.add(variables[i])
                redundant_variables.add(variables[j])

    strongest_corr_text = "None"
    if not top_corr.empty:
        strongest_corr_text = f"{top_corr.iloc[0]['Var1']} <-> {top_corr.iloc[0]['Var2']}"

    with st.container(border=True):
        st.subheader("3. Correlation Overview")

        r1, r2 = st.columns(2)
        r1.metric("Highly Correlated Pairs (≥ 0.70)", high_corr_pairs)
        r2.metric("Redundant Variables (≥ 0.90)", len(redundant_variables))

        st.write(f"**Strongest Correlation Pair:** {strongest_corr_text}")

        with st.expander("Open correlation heatmap and correlation table"):
            n_vars = len(selected_columns)
            fig_size = max(5, min(10, n_vars * 0.9))
            fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

            sns.heatmap(
                corr,
                cmap="coolwarm",
                annot=True if n_vars <= 12 else False,
                fmt=".2f",
                ax=ax,
                square=True,
            )

            ax.set_xticklabels(
                ax.get_xticklabels(),
                rotation=45,
                ha="right",
                rotation_mode="anchor",
            )
            ax.set_yticklabels(
                ax.get_yticklabels(),
                rotation=0,
            )

            plt.tight_layout()
            st.pyplot(fig)

            st.write(
                "These correlations show which variables move together. Some may disappear after conditioning on the other variables."
            )
            st.dataframe(top_corr)

    st.divider()

    # -------------------------------------------------
    # 5. LAMBDA ESTIMATION (CV)
    # -------------------------------------------------

    cv_lambda = None
    with st.spinner("Estimating lambda using cross-validation..."):
        try:
            cv_model = GraphicalLassoCV()
            cv_model.fit(X)
            cv_lambda = float(cv_model.alpha_)
        except Exception:
            cv_lambda = None

    # -------------------------------------------------
    # 6. GRAPHICAL LASSO + FEATURE NETWORK
    #    (Lambda control is now inside the expander)
    # -------------------------------------------------

    cov = np.cov(X.T)

    # Use session state to persist lambda across reruns
    if "log_lambda" not in st.session_state:
        st.session_state.log_lambda = -1.0

    lam = 10 ** st.session_state.log_lambda

    glasso_failed = False
    try:
        precision = graphical_lasso(cov, alpha=lam)[1]
    except Exception:
        glasso_failed = True
        precision = None

    # Build network (empty if glasso failed)
    G = nx.Graph()
    for v in variables:
        G.add_node(v)

    if not glasso_failed:
        for i in range(len(variables)):
            for j in range(i + 1, len(variables)):
                w = precision[i, j]
                if abs(w) > 1e-6:
                    G.add_edge(variables[i], variables[j], weight=abs(w))

    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    density = nx.density(G)
    sparsity = 1 - density
    feature_clusters_detected = nx.number_connected_components(G)

    strongest_dependency = "None"
    if G.number_of_edges() > 0:
        strongest_edge = max(G.edges(data=True), key=lambda x: x[2]["weight"])
        strongest_dependency = f"{strongest_edge[0]} <-> {strongest_edge[1]}"

    # --- Stability selection ---
    B = 20
    subsample_fraction = 0.8
    n = X.shape[0]

    edge_counts = {}
    if not glasso_failed:
        for _ in range(B):
            idx = np.random.choice(
                np.arange(n),
                size=max(2, int(subsample_fraction * n)),
                replace=False,
            )
            X_sub = X[idx]
            cov_sub = np.cov(X_sub.T)
            try:
                precision_sub = graphical_lasso(cov_sub, alpha=lam)[1]
            except Exception:
                continue
            for i in range(len(variables)):
                for j in range(i + 1, len(variables)):
                    if abs(precision_sub[i, j]) > 1e-6:
                        edge = tuple(sorted((variables[i], variables[j])))
                        edge_counts[edge] = edge_counts.get(edge, 0) + 1

    edge_prob = {edge: count / B for edge, count in edge_counts.items()}
    stable_edges = {e: p for e, p in edge_prob.items() if p >= 0.60}
    unstable_edges = {e: p for e, p in edge_prob.items() if p < 0.60}

    with st.container(border=True):
        st.subheader("4. Direct Relationships Between Variables")

        if glasso_failed:
            st.warning(
                "Graphical lasso failed at this λ. This typically happens when lambda is too small "
                "for the dataset. Use the slider below to increase λ and try again."
            )

        if not glasso_failed:
            f1, f2, f3 = st.columns(3)
            f1.metric("Direct Relationships", num_edges)
            f2.metric("Network Sparsity", f"{sparsity:.3f}")
            f3.metric("Feature Clusters", feature_clusters_detected)

            st.write(f"**Strongest Dependency:** {strongest_dependency}")

            st.write(
                "Network sparsity refers to the feature conditional dependence graph. Higher sparsity means fewer direct variable relationships remain after regularization."
            )

        with st.expander("Open interactive feature relationship graph", expanded=glasso_failed):

            # --- Lambda controls inside expander ---
            st.markdown("##### Lambda Selection")

            lc1, lc2 = st.columns(2)
            if cv_lambda is not None:
                lc1.metric("Suggested λ (CV)", f"{cv_lambda:.4f}")
            else:
                lc1.metric("Suggested λ (CV)", "Unavailable")

            lc2.metric("Selected λ", f"{lam:.4f}")

            st.slider(
                "log₁₀(λ) — adjust to explore different network structures",
                -3.0,
                0.0,
                step=0.1,
                key="log_lambda",
            )

            st.caption(
                "Cross-validation suggests a starting lambda. "
                "Tuning the slider lets you explore how the network changes. "
                "Stability selection (in Advanced Reliability Analysis below) helps verify which edges persist across subsamples."
            )

            if not glasso_failed:
                st.markdown("---")

                # --- Interactive graph ---
                net = Network(
                    height="450px",
                    width="100%",
                    bgcolor="white",
                    font_color="black",
                )

                for node in G.nodes():
                    net.add_node(node, label=node, color="skyblue")

                edge_weights = [d["weight"] for _, _, d in G.edges(data=True)]
                max_w = max(edge_weights) if edge_weights else 1.0

                for u, v, d in G.edges(data=True):
                    width = 1 + 6 * (d["weight"] / max_w)
                    net.add_edge(
                        u,
                        v,
                        width=width,
                        title=f"precision strength: {d['weight']:.4f}",
                    )

                net.barnes_hut(
                    gravity=-3000,
                    central_gravity=0.5,
                    spring_length=150,
                    spring_strength=0.08,
                )

                # Force the graph to center and stabilize on load
                net.set_options("""
                {
                    "physics": {
                        "barnesHut": {
                            "gravitationalConstant": -3000,
                            "centralGravity": 0.5,
                            "springLength": 150,
                            "springConstant": 0.08
                        },
                        "stabilization": {
                            "enabled": true,
                            "iterations": 200,
                            "updateInterval": 25
                        }
                    },
                    "interaction": {
                        "zoomView": true,
                        "dragView": true
                    }
                }
                """)

                net.save_graph("feature_network.html")

                # Inject JS to auto-fit the network after stabilization
                with open("feature_network.html", "r", encoding="utf-8") as f:
                    html_content = f.read()

                fit_script = """
                <script type="text/javascript">
                    document.addEventListener("DOMContentLoaded", function() {
                        // Wait for network to be available
                        var checkNetwork = setInterval(function() {
                            if (typeof network !== 'undefined' && network !== null) {
                                clearInterval(checkNetwork);
                                network.once("stabilizationIterationsDone", function() {
                                    network.fit({animation: {duration: 500, easingFunction: "easeInOutQuad"}});
                                });
                                // Fallback: fit after a short delay regardless
                                setTimeout(function() {
                                    network.fit({animation: {duration: 500, easingFunction: "easeInOutQuad"}});
                                }, 2000);
                            }
                        }, 100);
                    });
                </script>
                """

                html_content = html_content.replace("</body>", fit_script + "</body>")

                components.html(html_content, height=470)

                st.write(
                    "This graph shows variable relationships that remain after controlling for the other variables."
                )

    st.divider()

    # -------------------------------------------------
    # 7. SAMPLE STRUCTURE
    #    (K slider is now inside the expander)
    # -------------------------------------------------

    # Defaults for K
    max_k = min(8, max(2, data.shape[0] - 1))
    default_k = min(4, max_k)

    if "obs_k" not in st.session_state:
        st.session_state.obs_k = default_k

    k = st.session_state.obs_k

    pca = PCA(n_components=min(2, X.shape[1]))
    X_pca = pca.fit_transform(X)

    explained_var = pca.explained_variance_ratio_
    pc1_var = explained_var[0] * 100 if len(explained_var) > 0 else 0
    pc2_var = explained_var[1] * 100 if len(explained_var) > 1 else 0
    cumulative_var = explained_var.sum() * 100

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)

    cluster_sizes = pd.Series(labels).value_counts().sort_index()

    assigned_centroids = kmeans.cluster_centers_[labels]
    distances = np.linalg.norm(X - assigned_centroids, axis=1)

    outlier_count = min(5, len(distances))
    outlier_idx = np.argsort(distances)[-outlier_count:][::-1]

    duplicate_mask = data.duplicated(keep=False)
    duplicate_rows = data[duplicate_mask].copy()
    duplicate_count = int(duplicate_mask.sum())

    with st.container(border=True):
        st.subheader("5. Structure Between Observations")

        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Observation Clusters", k)
        o2.metric("PCA Variance (PC1+PC2)", f"{cumulative_var:.1f}%")
        o3.metric("Possible Outliers", outlier_count)
        o4.metric("Duplicate Observations", duplicate_count)

        st.write(
            "Observation clusters group similar rows. They are different from feature clusters, which group variables in the conditional dependence graph."
        )

        with st.expander("Open PCA cluster view, profiles, outliers, and duplicates"):

            # --- K slider inside expander ---
            st.slider(
                "Number of observation clusters (K)",
                min_value=2,
                max_value=max_k,
                step=1,
                key="obs_k",
            )

            st.markdown("---")

            # --- Interactive PCA plot with Plotly ---
            tab10_colors = [
                "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
            ]

            fig_pca = go.Figure()

            for cluster_id in range(k):
                mask = labels == cluster_id
                color = tab10_colors[cluster_id % len(tab10_colors)]

                fig_pca.add_trace(go.Scatter(
                    x=X_pca[mask, 0],
                    y=X_pca[mask, 1] if X_pca.shape[1] > 1 else np.zeros(mask.sum()),
                    mode="markers",
                    marker=dict(size=7, color=color, opacity=0.75),
                    name=f"Cluster {cluster_id}",
                    hovertemplate=(
                        f"Cluster {cluster_id}<br>"
                        "PC1: %{x:.2f}<br>"
                        "PC2: %{y:.2f}<extra></extra>"
                    ),
                ))

            # Cluster centers — color-coded to match their cluster
            centroids_pca = []
            for cluster_id in range(k):
                cluster_points = X_pca[labels == cluster_id]
                if cluster_points.shape[0] > 0:
                    centroids_pca.append(cluster_points.mean(axis=0))
                else:
                    centroids_pca.append(np.zeros(X_pca.shape[1]))
            centroids_pca = np.array(centroids_pca)

            for cluster_id in range(k):
                color = tab10_colors[cluster_id % len(tab10_colors)]
                cx = centroids_pca[cluster_id, 0]
                cy = centroids_pca[cluster_id, 1] if centroids_pca.shape[1] > 1 else 0

                fig_pca.add_trace(go.Scatter(
                    x=[cx],
                    y=[cy],
                    mode="markers+text",
                    marker=dict(
                        size=16,
                        color=color,
                        symbol="x",
                        line=dict(width=2, color="black"),
                    ),
                    text=[f"C{cluster_id}"],
                    textposition="top center",
                    textfont=dict(size=10, color="black"),
                    name=f"Center {cluster_id}",
                    showlegend=False,
                    hovertemplate=(
                        f"Center of Cluster {cluster_id}<br>"
                        "PC1: %{x:.2f}<br>"
                        "PC2: %{y:.2f}<extra></extra>"
                    ),
                ))

            fig_pca.update_layout(
                title="Observation Structure (PCA Projection)",
                xaxis_title=f"PC1 ({pc1_var:.1f}% variance)",
                yaxis_title=f"PC2 ({pc2_var:.1f}% variance)" if X_pca.shape[1] > 1 else "PC2",
                height=420,
                margin=dict(l=50, r=50, t=50, b=50),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=-0.25,
                    xanchor="center",
                    x=0.5,
                ),
            )

            st.plotly_chart(fig_pca, use_container_width=True)

            c1, c2, c3 = st.columns(3)
            c1.metric("PC1 Variance", f"{pc1_var:.1f}%")
            c2.metric("PC2 Variance", f"{pc2_var:.1f}%")
            c3.metric("Cumulative Variance", f"{cumulative_var:.1f}%")

            st.subheader("Cluster Sizes")
            cluster_df = pd.DataFrame(
                {
                    "Cluster": [f"Cluster {i}" for i in cluster_sizes.index],
                    "Number of Observations": cluster_sizes.values,
                }
            )
            st.dataframe(cluster_df)

            st.subheader("Cluster Feature Profiles")
            centroids_table = pd.DataFrame(kmeans.cluster_centers_, columns=variables)
            centroids_table["Cluster"] = [f"Cluster {i}" for i in range(k)]
            centroids_table = centroids_table.set_index("Cluster")

            st.write("These values are average standardized feature levels for each cluster.")
            st.dataframe(centroids_table)

            st.subheader("Possible Outliers")
            outlier_table = data.iloc[outlier_idx].copy()
            outlier_table.insert(0, "Original Row Index", data.index[outlier_idx])
            outlier_table.insert(
                1, "Assigned Cluster", [f"Cluster {labels[i]}" for i in outlier_idx]
            )
            outlier_table.insert(
                2, "Distance From Cluster Center", distances[outlier_idx]
            )

            st.write(
                "These observations are farthest from their assigned cluster centers. Review them to confirm whether they are valid unusual cases or possible issues."
            )
            st.dataframe(outlier_table)

            st.subheader("Possible Duplicate Observations")

            if duplicate_count > 0:
                st.write(
                    f"Duplicate observations across selected variables: **{duplicate_count}**"
                )
                duplicate_preview = duplicate_rows.copy()
                duplicate_preview.insert(0, "Original Row Index", duplicate_preview.index)
                st.write(
                    "These observations are identical across the selected variables. They may be valid repeated cases or possible data issues. Please verify them."
                )
                st.dataframe(duplicate_preview.head(10))
            else:
                st.write(
                    "No duplicate observations were found across the selected variables."
                )

    st.divider()

    # -------------------------------------------------
    # CONTRADICTION DETECTOR
    # -------------------------------------------------

    with st.container(border=True):
        st.subheader("6. Structural Contradictions")

        conditional_edges_set = set(tuple(sorted(e)) for e in G.edges())

        # Type 1: Strong correlation but NO conditional dependency
        phantom_links = []
        for _, row in corr_pairs.iterrows():
            if row["Correlation"] >= 0.50:
                edge = tuple(sorted((row["Var1"], row["Var2"])))
                if edge not in conditional_edges_set:
                    phantom_links.append({
                        "Variable 1": edge[0],
                        "Variable 2": edge[1],
                        "Correlation": round(row["Correlation"], 3),
                    })

        # Type 2: Weak correlation but conditional dependency EXISTS
        hidden_links = []
        for u, v, d in G.edges(data=True):
            edge_sorted = tuple(sorted((u, v)))
            corr_val = abs(corr.loc[u, v]) if u in corr.index and v in corr.columns else 0
            if corr_val < 0.30 and d["weight"] > 1e-6:
                hidden_links.append({
                    "Variable 1": edge_sorted[0],
                    "Variable 2": edge_sorted[1],
                    "Correlation": round(corr_val, 3),
                    "Conditional Strength": round(d["weight"], 4),
                })

        total_contradictions = len(phantom_links) + len(hidden_links)

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Contradictions", total_contradictions)
        c2.metric("Phantom Links", len(phantom_links))
        c3.metric("Hidden Links", len(hidden_links))

        if total_contradictions == 0:
            st.write(
                "No structural contradictions were detected. The correlation structure and conditional "
                "dependence structure are broadly consistent at the current lambda."
            )
        else:
            st.write(
                "Contradictions are pairs of variables where correlation and conditional dependence disagree. "
                "These are often the most interesting structural findings in a dataset."
            )

        if phantom_links:
            with st.expander(f"Phantom links — correlated but not conditionally dependent ({len(phantom_links)})"):
                st.write(
                    "These variable pairs show strong correlation but **no direct conditional dependency**. "
                    "Their apparent relationship is likely mediated through other variables in the dataset. "
                    "Treating them as directly related could be misleading."
                )
                st.dataframe(pd.DataFrame(phantom_links), use_container_width=True)

        if hidden_links:
            with st.expander(f"Hidden links — weakly correlated but conditionally dependent ({len(hidden_links)})"):
                st.write(
                    "These variable pairs show **weak or no correlation** but have a **direct conditional dependency**. "
                    "Their direct relationship is being masked because other variables in the system push them in "
                    "opposing directions. These are relationships that standard correlation analysis would miss entirely."
                )
                st.dataframe(pd.DataFrame(hidden_links), use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # 9. STRUCTURAL SUMMARY
    # -------------------------------------------------

    degree_dict = dict(G.degree())
    hub = max(degree_dict, key=degree_dict.get) if degree_dict else "None"

    # Least connected (among those with at least 1 edge)
    connected_nodes = {v: d for v, d in degree_dict.items() if d > 0}
    if connected_nodes:
        least_connected = min(connected_nodes, key=connected_nodes.get)
    else:
        least_connected = "None"

    # Bridge variable (highest betweenness centrality)
    bridge_var = "None"
    if num_edges > 0:
        betweenness = nx.betweenness_centrality(G)
        nonzero_betweenness = {v: b for v, b in betweenness.items() if b > 0}
        if nonzero_betweenness:
            bridge_var = max(nonzero_betweenness, key=nonzero_betweenness.get)

    with st.container(border=True):
        st.subheader("7. Structural Summary")

        s1, s2, s3 = st.columns(3)
        s1.metric("Variables Analyzed", num_nodes)
        s2.metric("Direct Relationships", num_edges)
        s3.metric("Stable Relationships", len(stable_edges))

        st.write(f"**Most Connected Variable:** {hub}")
        st.write(f"**Least Connected Variable:** {least_connected}")
        st.write(f"**Bridge Variable:** {bridge_var}")

        st.write(
            "The bridge variable has the highest betweenness centrality, meaning it sits on the most paths between other variables. "
            "Removing it would most disrupt the flow of information through the network."
        )

        st.write(
            "Stable relationships appear consistently across subsamples. These are more likely to represent robust structure."
        )

    st.divider()

    # -------------------------------------------------
    # INFLUENCE PROPAGATION
    # -------------------------------------------------

    with st.container(border=True):
        st.subheader("8. Influence Propagation")

        prop_target = st.selectbox(
            "Select a variable to shock",
            variables,
            key="prop_target",
        )

        prop_target_idx = variables.index(prop_target)

        if prop_target not in G.nodes() or G.degree(prop_target) == 0:
            st.write(
                f"**{prop_target}** has no direct conditional dependencies at the current lambda. "
                "There is no influence path to trace. Try lowering lambda or selecting a different variable."
            )
        else:
            # BFS-style propagation through the conditional dependence graph
            visited = {prop_target}
            current_layer = [prop_target]
            propagation_layers = []
            layer_num = 0

            while current_layer:
                next_layer = []
                for node in current_layer:
                    for neighbor in G.neighbors(node):
                        if neighbor not in visited:
                            visited.add(neighbor)
                            edge_weight = G[node][neighbor]["weight"]

                            # Compute expected shift using covariance
                            neighbor_idx = variables.index(neighbor)
                            if cov[prop_target_idx, prop_target_idx] > 1e-10:
                                expected_shift = cov[neighbor_idx, prop_target_idx] / cov[prop_target_idx, prop_target_idx]
                            else:
                                expected_shift = 0.0

                            next_layer.append({
                                "Variable": neighbor,
                                "Hop": layer_num + 1,
                                "Reached From": node,
                                "Edge Strength": round(edge_weight, 4),
                                "Expected Shift per 1σ": round(expected_shift, 3),
                            })

                if next_layer:
                    propagation_layers.extend(next_layer)
                current_layer = [item["Variable"] for item in next_layer]
                layer_num += 1

            if propagation_layers:
                prop_df = pd.DataFrame(propagation_layers)
                max_hop = prop_df["Hop"].max()

                p1, p2, p3 = st.columns(3)
                p1.metric("Variables Reached", len(propagation_layers))
                p2.metric("Propagation Depth", f"{max_hop} hops")
                p3.metric("Variables Unreached", len(variables) - len(visited))

                st.write(
                    f"A shock to **{prop_target}** propagates through the conditional dependence network "
                    f"reaching **{len(propagation_layers)}** other variables across **{max_hop}** hops."
                )

                if len(visited) < len(variables):
                    unreached = [v for v in variables if v not in visited]
                    st.write(
                        f"**Unreached variables:** {', '.join(unreached)}. "
                        "These belong to separate components of the dependency graph and are structurally isolated from the shock."
                    )

                with st.expander("Open propagation path details"):
                    for hop in range(1, max_hop + 1):
                        hop_data = prop_df[prop_df["Hop"] == hop]
                        st.markdown(f"**Hop {hop}** — {len(hop_data)} variable{'s' if len(hop_data) != 1 else ''} reached")
                        st.dataframe(hop_data, use_container_width=True)
            else:
                st.write(
                    f"**{prop_target}** is connected but no further propagation occurs beyond direct neighbors."
                )

    st.divider()

    # -------------------------------------------------
    # POSSIBLE WORLDS SANDBOX
    # -------------------------------------------------

    scenario_target = st.selectbox("Sandbox target variable", variables, key="sandbox_target")
    scenario_shift = st.slider(
        "Target shift (standard deviations)",
        min_value=-2.0,
        max_value=2.0,
        value=1.0,
        step=0.1,
        key="sandbox_shift"
    )

    target_idx = variables.index(scenario_target)
    target_variance = cov[target_idx, target_idx]

    shift_vec = np.zeros(len(variables))
    shift_vec[target_idx] = scenario_shift

    if target_variance > 1e-10:
        for j in range(len(variables)):
            if j != target_idx:
                shift_vec[j] = cov[j, target_idx] / target_variance * scenario_shift

    abs_shift = np.abs(shift_vec)
    ranked_idx = np.argsort(abs_shift)[::-1]

    direct_neighbors = []
    if scenario_target in G.nodes():
        neighbors = list(G.neighbors(scenario_target))
        neighbors = sorted(
            neighbors,
            key=lambda n: abs(G[scenario_target][n]["weight"]),
            reverse=True,
        )
        direct_neighbors = neighbors

    conservative_idx = [target_idx]
    for idx in ranked_idx:
        if idx != target_idx and len(conservative_idx) < 4:
            conservative_idx.append(idx)

    cluster_idx = [target_idx]
    for nbh in direct_neighbors[:4]:
        cluster_idx.append(variables.index(nbh))

    cluster_idx = list(dict.fromkeys(cluster_idx))

    system_idx = [idx for idx in ranked_idx[:6]]

    conservative_df = pd.DataFrame(
        {
            "Variable": [variables[i] for i in conservative_idx],
            "Expected Shift (std)": [round(float(shift_vec[i]), 3) for i in conservative_idx],
            "Relative Importance": [role_from_shift(shift_vec[i]) for i in conservative_idx],
        }
    )

    cluster_df_sandbox = pd.DataFrame(
        {
            "Variable": [variables[i] for i in cluster_idx],
            "Expected Shift (std)": [round(float(shift_vec[i]), 3) for i in cluster_idx],
            "Relative Importance": [role_from_shift(shift_vec[i]) for i in cluster_idx],
        }
    )

    system_df = pd.DataFrame(
        {
            "Variable": [variables[i] for i in system_idx],
            "Expected Shift (std)": [round(float(shift_vec[i]), 3) for i in system_idx],
            "Relative Importance": [role_from_shift(shift_vec[i]) for i in system_idx],
        }
    )

    conservative_score = consistency_from_shift_vector(shift_vec[conservative_idx])
    cluster_score = consistency_from_shift_vector(shift_vec[cluster_idx])
    system_score = consistency_from_shift_vector(shift_vec[system_idx])

    system_top_mover = "None"
    for idx in system_idx:
        if idx != target_idx:
            system_top_mover = variables[idx]
            break

    affected_count = int(np.sum(np.abs(shift_vec) >= 0.20))

    with st.container(border=True):
        st.subheader("9. Possible Worlds Sandbox")

        sb1, sb2 = st.columns(2)
        sb1.metric("Target Shift", f"{scenario_shift:+.1f} std")
        sb2.metric("Affected Variables", affected_count)

        st.write(f"**Target Variable:** {scenario_target}")
        st.write(f"**Strongest Co-Mover:** {system_top_mover}")

        st.write(
            "This sandbox does not replace the main analysis. It creates compact what-if scenarios that are statistically consistent with the learned structure of the dataset."
        )

        tab1, tab2, tab3 = st.tabs(
            ["Conservative", "Cluster-driven", "System-wide"]
        )

        with tab1:
            c1, c2 = st.columns([1, 2])
            c1.metric("Consistency Score", f"{conservative_score}/100")
            c2.write(
                f"**Interpretation:** {scenario_explanation('Conservative adjustment', scenario_target, scenario_shift, conservative_df[conservative_df['Variable'] != scenario_target])}"
            )
            st.dataframe(conservative_df, use_container_width=True)

        with tab2:
            c1, c2 = st.columns([1, 2])
            c1.metric("Consistency Score", f"{cluster_score}/100")
            c2.write(
                f"**Interpretation:** {scenario_explanation('Cluster-driven response', scenario_target, scenario_shift, cluster_df_sandbox[cluster_df_sandbox['Variable'] != scenario_target])}"
            )
            st.dataframe(cluster_df_sandbox, use_container_width=True)

        with tab3:
            c1, c2 = st.columns([1, 2])
            c1.metric("Consistency Score", f"{system_score}/100")
            c2.write(
                f"**Interpretation:** {scenario_explanation('System-wide response', scenario_target, scenario_shift, system_df[system_df['Variable'] != scenario_target])}"
            )
            st.dataframe(system_df, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # 11. DATASET READINESS SCORE
    # -------------------------------------------------

    readiness_score = 100
    readiness_score -= min(20, missing_total * 2)
    readiness_score -= min(15, duplicate_count * 2)
    readiness_score -= min(15, len(redundant_variables) * 3)
    readiness_score -= min(15, outlier_count * 2)

    if num_edges > 0:
        stable_ratio = len(stable_edges) / num_edges
        readiness_score += int(10 * stable_ratio)

    readiness_score = max(0, min(100, readiness_score))

    if readiness_score >= 80:
        readiness_label = "High quality dataset"
    elif readiness_score >= 60:
        readiness_label = "Usable but review flagged issues"
    else:
        readiness_label = "Significant data issues detected"

    with st.container(border=True):
        st.subheader("10. Dataset Readiness")

        rd1, rd2 = st.columns([1, 2])
        rd1.metric("Readiness Score", f"{readiness_score}/100")
        rd2.write(f"**Assessment:** {readiness_label}")

        st.write(
            "This score is a practical summary based on missing values, duplicates, redundancy, outliers, and graph stability. It is a guide, not a strict rule."
        )

    st.divider()

    # -------------------------------------------------
    # COMPUTED VALUES FOR DOWNLOADABLE REPORT
    # -------------------------------------------------

    class_imbalance_text = "Not applicable"
    if target_candidate is not None and target_candidate in df.columns:
        target_series = df[target_candidate].dropna()
        value_counts = target_series.value_counts(normalize=True)

        if len(value_counts) == 2:
            minority_pct = round(value_counts.min() * 100, 2)
            class_imbalance_text = f"{minority_pct}% positive/minority class"
        else:
            class_imbalance_text = "Detected target is not binary"

    if task_guess in ["Classification", "Possibly Classification"]:
        recommended_models = "logistic regression, random forest"
    elif task_guess == "Regression / Continuous Modeling":
        recommended_models = "linear regression, random forest regression"
    else:
        recommended_models = "PCA, clustering, anomaly detection"

    # -------------------------------------------------
    # KEY INSIGHTS
    # -------------------------------------------------

    sparsity_comment = (
        "highly sparse"
        if sparsity >= 0.8
        else "moderately sparse"
        if sparsity >= 0.5
        else "densely connected"
    )

    insights = [
        f"The dataset contains {data.shape[0]} observations and {len(variables)} selected variables.",
        f"The feature dependency graph is {sparsity_comment}, suggesting that only a subset of variables show direct relationships.",
        f"The strongest direct dependency occurs between {strongest_dependency}.",
        f"{k} observation clusters were detected, suggesting possible subgroups or regimes in the dataset.",
        f"{len(redundant_variables)} variables appear potentially redundant based on very high pairwise correlation.",
        f"{outlier_count} observations appear unusually far from their assigned cluster centers.",
        f"{duplicate_count} duplicate observations were detected across the selected variables.",
        f"{len(phantom_links)} phantom links were found (correlated but not conditionally dependent), and {len(hidden_links)} hidden links were found (weakly correlated but conditionally dependent).",
        f"In the current sandbox, shifting {scenario_target} by {scenario_shift:+.1f} std is most strongly associated with movement in {system_top_mover}.",
    ]

    with st.container(border=True):
        st.subheader("11. Key Insights")

        for item in insights:
            st.write(f"• {item}")

    st.divider()

    # -------------------------------------------------
    # 14. DOWNLOADABLE REPORT
    # -------------------------------------------------

    cv_lambda_text = f"{cv_lambda:.4f}" if cv_lambda is not None else "Unavailable"

    report_text = f"""
KENTE Dataset Analysis Report

Samples: {data.shape[0]}
Variables: {len(variables)}
Dataset type detected: {task_guess}
Suggested lambda (CV): {cv_lambda_text}
Selected lambda: {lam:.4f}

Feature clusters detected: {feature_clusters_detected}
Observation clusters detected: {k}
Redundant variables: {len(redundant_variables)}
Strongest dependency: {strongest_dependency}
Network sparsity: {sparsity:.3f}

Possible outliers flagged: {outlier_count}
Duplicate observations: {duplicate_count}
Class imbalance: {class_imbalance_text}
Readiness score: {readiness_score}/100
Readiness assessment: {readiness_label}

Recommended models: {recommended_models}

Current Sandbox Scenario
Target variable: {scenario_target}
Target shift (std): {scenario_shift:+.1f}
Strongest co-mover: {system_top_mover}
Conservative consistency: {conservative_score}/100
Cluster-driven consistency: {cluster_score}/100
System-wide consistency: {system_score}/100

Key Insights:
- The dataset contains {data.shape[0]} observations and {len(variables)} selected variables.
- The feature dependency graph is {sparsity_comment}.
- The strongest direct dependency occurs between {strongest_dependency}.
- {k} observation clusters were detected.
- {len(redundant_variables)} variables appear potentially redundant.
- {outlier_count} observations appear unusually distant from their cluster centers.
- {duplicate_count} duplicate observations were detected.
- {len(phantom_links)} phantom links and {len(hidden_links)} hidden links were detected as structural contradictions.
- In the current sandbox, shifting {scenario_target} by {scenario_shift:+.1f} std is most strongly associated with movement in {system_top_mover}.

KENTE is designed to support careful dataset understanding through a unified exploratory workflow.

Developed by Worlasi Kofi Dzam
© 2026
"""

    report_buffer = io.StringIO()
    report_buffer.write(report_text)

    with st.container(border=True):
        st.subheader("12. Downloadable Report")

        st.download_button(
            label="Download Dataset Analysis Report",
            data=report_buffer.getvalue(),
            file_name="kente_dataset_analysis_report.txt",
            mime="text/plain",
        )

    st.divider()

    # -------------------------------------------------
    # 15. ADVANCED VIEW
    # -------------------------------------------------

    with st.expander("Advanced Reliability Analysis"):

        a1, a2 = st.columns(2)
        a1.metric("Stable Edges", len(stable_edges))
        a2.metric("Unstable Edges", len(unstable_edges))

        st.subheader("Stability Selection Table")

        prob_table = pd.DataFrame(
            [(e[0], e[1], p) for e, p in edge_prob.items()],
            columns=["Var1", "Var2", "Selection Probability"],
        )

        if not prob_table.empty:
            st.dataframe(prob_table.sort_values("Selection Probability", ascending=False))
        else:
            st.write("No edges were recovered across subsamples.")

        st.subheader("Stability Selection Path")

        lambda_grid = np.logspace(-3, 0, 10)
        instability = []

        for lam_test in lambda_grid:
            temp_counts = {}

            for _ in range(B):
                idx = np.random.choice(
                    np.arange(n),
                    size=max(2, int(subsample_fraction * n)),
                    replace=False,
                )

                X_sub = X[idx]
                cov_sub = np.cov(X_sub.T)

                try:
                    precision_sub = graphical_lasso(cov_sub, alpha=lam_test)[1]
                except Exception:
                    continue

                for i in range(len(variables)):
                    for j in range(i + 1, len(variables)):
                        if abs(precision_sub[i, j]) > 1e-6:
                            edge = (i, j)
                            temp_counts[edge] = temp_counts.get(edge, 0) + 1

            probs = [count / B for count in temp_counts.values()]
            instability.append(np.mean([2 * p * (1 - p) for p in probs]) if probs else 0)

        fig2, ax2 = plt.subplots(figsize=(6, 3.5))
        ax2.plot(lambda_grid, instability, marker="o", markersize=4)
        ax2.axhline(0.1, color="red", linestyle="--")
        ax2.set_xscale("log")
        ax2.set_xlabel("Lambda")
        ax2.set_ylabel("Instability")
        plt.tight_layout()
        st.pyplot(fig2)

        st.write(
            "Lower instability means the graph changes less across subsamples. This indicates more reliable structure."
        )

        st.subheader("Edge Explanation")

        if G.number_of_edges() > 0:
            edge_list = list(G.edges())
            edge_choice = st.selectbox("Select an edge to inspect", edge_list)

            i = variables.index(edge_choice[0])
            j = variables.index(edge_choice[1])

            partial_corr = -precision[i, j] / np.sqrt(precision[i, i] * precision[j, j])
            prob = edge_prob.get(tuple(sorted(edge_choice)), 0)

            st.write(f"Partial correlation: **{partial_corr:.3f}**")
            st.write(f"Selection probability: **{prob:.3f}**")

            if prob >= 0.60:
                st.write("This edge appears stable across subsamples.")
            else:
                st.write("This edge appears unstable across subsamples.")

    st.divider()

    # -------------------------------------------------
    # 16. CLOSING SECTION
    # -------------------------------------------------

    with st.container(border=True):
        st.subheader("About KENTE")

        st.write(
            "Inspired by the Ghanaian Kente cloth, KENTE treats variables as threads and relationships as the structure that emerges when they are understood together."
        )

        st.write(
            "Its goal is to help users approach datasets with more clarity, context, and intuition by combining multiple views of structure rather than relying on a single lens."
        )

        st.caption("Developed by Worlasi Kofi Dzam. © 2026")