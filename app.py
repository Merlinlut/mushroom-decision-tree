# app.py - Mushroom Decision Tree Explorer (Streamlit)
import os
import io
import requests
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="Mushroom Decision Tree Explorer", layout="wide")
st.title("🍄 Mushroom Decision Tree Explorer")
st.write("Decision Tree classification pada dataset Mushroom (UCI).")

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data"
LOCAL_CSV = "mushrooms.csv"

# Column names according to UCI dataset description
COLUMN_NAMES = [
    "class", "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root", "stalk-surface-above-ring", "stalk-surface-below-ring",
    "stalk-color-above-ring", "stalk-color-below-ring", "veil-type", "veil-color",
    "ring-number", "ring-type", "spore-print-color", "population", "habitat"
]


@st.cache_data(show_spinner=False)
def download_and_load(url=DATA_URL, local_path=LOCAL_CSV):
    # If already downloaded, read local file
    if os.path.exists(local_path):
        df = pd.read_csv(local_path)
        return df

    # Download raw data from UCI
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    content = r.text

    # The dataset has no header and comma-separated values
    df = pd.read_csv(io.StringIO(content), header=None)
    df.columns = COLUMN_NAMES
    # Save local copy for reuse
    df.to_csv(local_path, index=False)
    return df


# Load data
try:
    df = download_and_load()
except Exception as e:
    st.error(f"Gagal mengunduh dataset otomatis: {e}")
    st.stop()

# Map class values to readable labels
df["class_label"] = df["class"].map({"e": "edible", "p": "poisonous"})

# --- 1. Import Library (ditampilkan sebagai info) ---
st.sidebar.header("Info")
st.sidebar.markdown("**Dataset:** UCI Mushroom (agaricus-lepiota)\n- 8124 rows, 23 columns\n- Target: `class` (e = edible, p = poisonous)")

# --- 2. Menampilkan semua data ---
st.subheader("Data (5 baris pertama)")
st.dataframe(df.head())

st.markdown(f"**Ukuran dataset:** {df.shape[0]} baris × {df.shape[1]} kolom")

# --- 3. Grouping ---
st.subheader("Grouping: Jumlah per Kelas")
grouping = df["class_label"].value_counts().rename_axis("class").reset_index(name="count")
st.table(grouping)

# Show a small bar chart
fig_g, ax_g = plt.subplots()
grouping.plot.bar(x="class", y="count", legend=False, ax=ax_g)
ax_g.set_ylabel("Count")
ax_g.set_title("Jumlah Mushrooms per Kelas")
st.pyplot(fig_g)

# --- Prepare encoding for modeling ---
# We'll encode all categorical features to numeric using LabelEncoder
features = [c for c in df.columns if c not in ("class", "class_label")]
encoders = {}
encoded_df = pd.DataFrame()

for col in features:
    le = LabelEncoder()
    # fill missing values in stalk-root (if any) with a placeholder
    if df[col].isnull().any():
        df[col] = df[col].fillna("missing")
    encoded_df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# target encoding
target_le = LabelEncoder()
y = target_le.fit_transform(df["class_label"])  # edible/poisonous -> 0/1

# --- 4. Training and Testing parameters (sidebar) ---
st.sidebar.header("Training Controls")
test_size_pct = st.sidebar.slider("Test set (%)", 10, 40, 20)
test_size = test_size_pct / 100.0
random_state = st.sidebar.number_input("Random seed", value=42, step=1)
max_depth = st.sidebar.slider("Max tree depth (None=auto)", 1, 20, 6)

# Button to run training
train_button = st.sidebar.button("Train Decision Tree")

# Placeholders to store model and results
clf = None
results = {}

if train_button:
    st.subheader("Training & Testing")
    X_train, X_test, y_train, y_test = train_test_split(
        encoded_df, y, test_size=test_size, random_state=int(random_state), stratify=y
    )

    clf = DecisionTreeClassifier(max_depth=None if max_depth == 0 else max_depth, random_state=int(random_state))
    clf.fit(X_train, y_train)

    # Predictions
    y_pred = clf.predict(X_test)

    # --- 5. Decision Tree (trained model) ---
    st.markdown("**Model**: `sklearn.tree.DecisionTreeClassifier`")
    # textual rules (short)
    st.subheader("Decision Tree (Text Representation - partial)")
    try:
        tree_text = export_text(clf, feature_names=list(encoded_df.columns))
        # show first 800 characters to keep UI tidy
        st.code(tree_text[:2000])
    except Exception:
        st.write("Terlalu besar untuk menampilkan seluruh aturan teks.")

    # --- 6. Prediksi Akurasi ---
    acc = accuracy_score(y_test, y_pred)
    st.subheader("Prediksi Akurasi")
    st.write(f"Akurasi pada test set: **{acc:.4f}**")

    # save to results for later
    results["accuracy"] = float(acc)

    # --- 7. Classification Report ---
    st.subheader("Classification Report")
    target_names = list(target_le.classes_)  # ['edible', 'poisonous']
    report = classification_report(y_test, y_pred, target_names=target_names)
    st.text(report)
    results["classification_report"] = report

    # --- Confusion matrix (display here) ---
    cm = confusion_matrix(y_test, y_pred)
    st.subheader("Confusion Matrix")
    fig_cm, ax_cm = plt.subplots()
    cax = ax_cm.matshow(cm, cmap="Blues")
    fig_cm.colorbar(cax)
    ax_cm.set_xticklabels([""] + target_names)
    ax_cm.set_yticklabels([""] + target_names)
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("True")
    for (i, j), val in np.ndenumerate(cm):
        ax_cm.text(j, i, int(val), ha='center', va='center')
    st.pyplot(fig_cm)
    results["confusion_matrix"] = cm.tolist()

    # --- 8. Visualisasi Decision Tree (plot) ---
    st.subheader("Visualisasi Decision Tree")
    # The tree may be large - we plot with limited depth if necessary for clarity
    fig_tree, ax_tree = plt.subplots(figsize=(20, 10))
    try:
        plot_tree(clf, feature_names=encoded_df.columns, class_names=target_names, filled=True, max_depth=4, ax=ax_tree)
        ax_tree.set_title("Decision Tree (depth limited view)")
        st.pyplot(fig_tree)
    except Exception as e:
        st.write("Gagal membuat visualisasi pohon (terlalu besar).", e)

    # Save clf in session_state to use for prediction input
    st.session_state["clf_trained"] = True
    st.session_state["clf_model"] = clf
    st.session_state["encoders"] = encoders
    st.session_state["target_le"] = target_le
    st.session_state["encoded_df_columns"] = list(encoded_df.columns)

else:
    # If previously trained in this session, reload
    if st.session_state.get("clf_trained", False):
        clf = st.session_state.get("clf_model")
        encoders = st.session_state.get("encoders")
        target_le = st.session_state.get("target_le")
        encoded_df_cols = st.session_state.get("encoded_df_columns", list(encoded_df.columns))
        st.info("Model sebelumnya tersedia dari sesi ini. Anda dapat langsung gunakan form Prediksi di bawah.")
    else:
        st.info("Silakan tekan tombol **Train Decision Tree** di sidebar untuk melatih model sebelum melakukan prediksi input.")

# --- 9. Klasifikasi / Prediksi Input ---
st.subheader("🔮 Klasifikasi / Prediksi Input Manual")
st.markdown("Pilih fitur-fitur jamur (kategori) untuk melakukan prediksi apakah **edible** atau **poisonous**.")

# Build the form with categorical selectboxes (original string values)
with st.form("mushroom_predict_form"):
    user_input = {}
    for col in features:
        # unique sorted values for the column
        options = sorted(df[col].astype(str).unique().tolist())
        # default value is the most frequent category
        default_val = df[col].mode().iloc[0]
        user_input[col] = st.selectbox(f"{col}", options, index=options.index(default_val) if default_val in options else 0)

    pred_btn = st.form_submit_button("Prediksi")

if pred_btn:
    if st.session_state.get("clf_trained", False):
        # Encode the user input using the fit LabelEncoders
        sample_encoded = []
        for col in features:
            le = encoders[col]
            val = str(user_input[col])
            # if unseen category appears, handle by adding or mapping to unknown (we'll attempt to transform; if fails, use -1)
            try:
                encoded_val = int(le.transform([val])[0])
            except Exception:
                # unseen value: extend encoder classes (fallback)
                # Map unseen to -1 (this is a simple fallback; model may not like it but won't crash)
                encoded_val = -1
            sample_encoded.append(encoded_val)

        sample_arr = np.array(sample_encoded).reshape(1, -1)
        # If any -1 present, warn user (informational)
        if (sample_arr == -1).any():
            st.warning("Input mengandung kategori yang tidak ada saat pelatihan; hasil mungkin tidak akurat.")

        model = st.session_state["clf_model"]
        pred_encoded = model.predict(sample_arr)[0]
        pred_label = target_le.inverse_transform([pred_encoded])[0]
        st.success(f"Hasil Prediksi: **{pred_label}**")
    else:
        st.error("⚠️ Model belum dilatih. Tekan tombol **Train Decision Tree** di sidebar terlebih dahulu.")

# Provide option to download processed CSV or raw dataset
st.markdown("---")
st.subheader("Ekspor / Download")
col1, col2 = st.columns(2)
with col1:
    st.markdown("**Download dataset (raw UCI)**")
    st.download_button("Download CSV (raw)", data=open(LOCAL_CSV, "rb").read(), file_name="mushrooms.csv", mime="text/csv")
with col2:
    st.markdown("**Download encoded dataset (numeric)**")
    encoded_df["class"] = y
    csv_encoded = encoded_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Encoded CSV", data=csv_encoded, file_name="mushrooms_encoded.csv", mime="text/csv")

st.markdown("----")
st.caption("Catatan: Aplikasi ini mengunduh dataset dari UCI jika belum ada. Semua fitur kategorikal di-encode untuk pelatihan Decision Tree.")
