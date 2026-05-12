import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ── Intentar importar sklearn_extra para K-Medoids ──────────────────────────
try:
    from sklearn_extra.cluster import KMedoids
    KMEDOIDS_AVAILABLE = True
except ImportError:
    KMEDOIDS_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# Configuración de página
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Unsupervised Models App",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Streamlit Unsupervised Models App")
st.markdown("Aplicación interactiva para clustering con modelos no supervisados.")

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA INPUT
# ─────────────────────────────────────────────────────────────────────────────
st.header("1️⃣ Data Input")

uploaded_file = st.file_uploader("Sube un archivo CSV", type=["csv"])

if uploaded_file is None:
    st.info("Por favor sube un archivo CSV para comenzar.")
    st.stop()

df_raw = pd.read_csv(uploaded_file)
st.subheader("Vista previa del dataset")
st.dataframe(df_raw.head(20), use_container_width=True)
st.write(f"**Filas:** {df_raw.shape[0]} | **Columnas:** {df_raw.shape[1]}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. FEATURE SELECTION
# ─────────────────────────────────────────────────────────────────────────────
st.header("2️⃣ Feature Selection")

feature_mode = st.radio(
    "Selecciona el modo de características:",
    ["Manual Selection", "PCA Reduction"],
    horizontal=True,
)

all_columns = df_raw.columns.tolist()

if feature_mode == "Manual Selection":
    selected_features = st.multiselect(
        "Selecciona al menos 2 características:",
        options=all_columns,
        default=all_columns[:min(3, len(all_columns))],
    )
    if len(selected_features) < 2:
        st.warning("⚠️ Selecciona al menos 2 características.")
        st.stop()
else:
    n_components = st.slider(
        "Número de componentes PCA (mínimo 2):",
        min_value=2,
        max_value=min(len(all_columns), 10),
        value=2,
    )
    selected_features = all_columns  # usamos todas las columnas antes de PCA

# ─────────────────────────────────────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
st.header("3️⃣ Preprocessing")

df_work = df_raw[selected_features].copy()

# Encode categóricas
le = LabelEncoder()
for col in df_work.select_dtypes(include=["object", "category"]).columns:
    df_work[col] = le.fit_transform(df_work[col].astype(str))

# Eliminar filas con NaN
df_work.dropna(inplace=True)

# Escalar
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_work)

# PCA (si corresponde)
if feature_mode == "PCA Reduction":
    pca = PCA(n_components=n_components)
    X_scaled = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_
    st.write(f"**Varianza explicada por componentes:** {[f'{v:.2%}' for v in explained]}")
    st.write(f"**Total varianza explicada:** {sum(explained):.2%}")
    X_for_plot = X_scaled[:, :2]
    n_features_selected = n_components
else:
    X_for_plot = X_scaled[:, :2]
    n_features_selected = len(selected_features)

st.success(f"✅ Preprocesamiento completado. Muestras: **{X_scaled.shape[0]}** | Features finales: **{X_scaled.shape[1]}**")

# ─────────────────────────────────────────────────────────────────────────────
# 4. MODEL SELECTION & HYPERPARAMETER TUNING
# ─────────────────────────────────────────────────────────────────────────────
st.header("4️⃣ Model Selection & Hyperparameter Tuning")

algo_options = ["K-Means", "DBSCAN", "Hierarchical Clustering"]
if KMEDOIDS_AVAILABLE:
    algo_options.insert(1, "K-Medoids")

algorithm = st.selectbox("Selecciona el algoritmo de clustering:", algo_options)

model = None
labels = None

if algorithm == "K-Means":
    n_clusters = st.slider("n_clusters", min_value=2, max_value=15, value=3)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")

elif algorithm == "K-Medoids":
    n_clusters = st.slider("n_clusters", min_value=2, max_value=15, value=3)
    metric = st.selectbox("metric", ["euclidean", "manhattan", "cosine"])
    model = KMedoids(n_clusters=n_clusters, metric=metric, random_state=42)

elif algorithm == "DBSCAN":
    eps = st.slider("eps", min_value=0.1, max_value=5.0, value=0.5, step=0.1)
    min_samples = st.slider("min_samples", min_value=2, max_value=20, value=5)
    model = DBSCAN(eps=eps, min_samples=min_samples)

elif algorithm == "Hierarchical Clustering":
    n_clusters = st.slider("n_clusters", min_value=2, max_value=15, value=3)
    linkage = st.selectbox("linkage", ["ward", "complete", "average", "single"])
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)

# ─────────────────────────────────────────────────────────────────────────────
# 5. RUN CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────
if st.button("🚀 Ejecutar Clustering", type="primary"):
    with st.spinner("Ejecutando modelo..."):
        labels = model.fit_predict(X_scaled)

    n_labels = len(set(labels)) - (1 if -1 in labels else 0)

    # ── OUTPUT ────────────────────────────────────────────────────────────────
    st.header("5️⃣ Output")

    df_result = df_raw.loc[df_work.index].copy()
    df_result["Cluster"] = labels
    st.subheader("Dataset con etiquetas de cluster")
    st.dataframe(df_result, use_container_width=True)

    st.subheader("Distribución de clusters")
    cluster_counts = pd.Series(labels).value_counts().sort_index()
    st.bar_chart(cluster_counts)

    # ── VISUALIZATION ─────────────────────────────────────────────────────────
    st.header("6️⃣ Visualization")

    if n_features_selected == 2:
        # 2D scatter plot directo
        fig, ax = plt.subplots(figsize=(8, 5))
        unique_labels = sorted(set(labels))
        colors = cm.tab10(np.linspace(0, 1, len(unique_labels)))
        for lbl, col in zip(unique_labels, colors):
            mask = labels == lbl
            label_name = f"Ruido" if lbl == -1 else f"Cluster {lbl}"
            ax.scatter(X_for_plot[mask, 0], X_for_plot[mask, 1],
                       c=[col], label=label_name, s=40, alpha=0.7)
        ax.set_xlabel("Feature 1" if feature_mode == "Manual Selection" else "PC 1")
        ax.set_ylabel("Feature 2" if feature_mode == "Manual Selection" else "PC 2")
        ax.set_title(f"{algorithm} — 2D Scatter Plot")
        ax.legend()
        st.pyplot(fig)

    else:
        # >2 features → aplicar PCA para visualización
        st.info("Más de 2 features detectadas: se aplica PCA para la visualización 2D.")
        pca_vis = PCA(n_components=2)
        X_vis = pca_vis.fit_transform(X_scaled)
        fig, ax = plt.subplots(figsize=(8, 5))
        unique_labels = sorted(set(labels))
        colors = cm.tab10(np.linspace(0, 1, len(unique_labels)))
        for lbl, col in zip(unique_labels, colors):
            mask = labels == lbl
            label_name = "Ruido" if lbl == -1 else f"Cluster {lbl}"
            ax.scatter(X_vis[mask, 0], X_vis[mask, 1],
                       c=[col], label=label_name, s=40, alpha=0.7)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_title(f"{algorithm} — PCA 2D Visualization")
        ax.legend()
        st.pyplot(fig)

    # ── EVALUATION ────────────────────────────────────────────────────────────
    st.header("7️⃣ Evaluation")

    valid_mask = labels != -1   # ignorar ruido de DBSCAN
    n_valid = sum(valid_mask)
    n_unique_valid = len(set(labels[valid_mask]))

    if n_valid > 1 and n_unique_valid >= 2:
        sil = silhouette_score(X_scaled[valid_mask], labels[valid_mask])
        dbi = davies_bouldin_score(X_scaled[valid_mask], labels[valid_mask])

        col1, col2 = st.columns(2)
        col1.metric(
            "Silhouette Score",
            f"{sil:.4f}",
            help="Rango [-1, 1]. Valores más altos indican mejor separación de clusters.",
        )
        col2.metric(
            "Davies-Bouldin Index",
            f"{dbi:.4f}",
            help="Valores más bajos indican clusters mejor separados.",
        )

        # Interpretación
        st.markdown("**Interpretación:**")
        if sil >= 0.5:
            st.success(f"✅ Silhouette Score = {sil:.4f} — Clusters bien definidos.")
        elif sil >= 0.25:
            st.warning(f"⚠️ Silhouette Score = {sil:.4f} — Estructura moderada.")
        else:
            st.error(f"❌ Silhouette Score = {sil:.4f} — Clusters poco claros.")

        if dbi <= 1.0:
            st.success(f"✅ Davies-Bouldin Index = {dbi:.4f} — Buena separación.")
        else:
            st.warning(f"⚠️ Davies-Bouldin Index = {dbi:.4f} — Considere ajustar hiperparámetros.")
    else:
        st.warning("⚠️ No hay suficientes clusters válidos para calcular métricas de evaluación.")

    st.success("✅ Clustering completado exitosamente.")
