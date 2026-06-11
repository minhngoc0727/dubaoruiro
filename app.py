import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import io

# 1) SET PAGE CONFIG (Lệnh đầu tiên của Streamlit)
st.set_page_config(
    layout="wide",
    page_title="Hệ Thống Phát Hiện Giao Dịch Gian Lận",
    page_icon="🛡️"
)

# 2) IMPORT & CÁC HÀM CACHE DÙNG CHUNG
@st.cache_data
def load_data(file_bytes, file_name):
    try:
        if file_name.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(file_bytes))
        elif file_name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(io.BytesIO(file_bytes))
        else:
            return None
        return df
    except Exception as e:
        st.error(f"Lỗi khi đọc file dữ liệu: {e}")
        return None

# Định nghĩa danh sách các biến đặc trưng và biến mục tiêu dựa theo notebook
FEATURES = [f"X_{i}" for i in range(1, 15)]
TARGET = "default"

# 3) SIDEBAR (TP1) - VÙNG CẤU HÌNH
with st.sidebar:
    st.header("⚙️ Cấu hình & Tải dữ liệu")
    
    # Tải dữ liệu mẫu
    uploaded_file = st.file_uploader(
        "Tải lên tệp dữ liệu huấn luyện (CSV hoặc Excel)", 
        type=["csv", "xlsx", "xls"],
        help="Chọn tệp dữ liệu chứa 14 cột đặc trưng (X_1 đến X_14) và cột mục tiêu 'default'."
    )
    
    st.divider()
    
    # Lựa chọn mô hình AI
    st.subheader("🤖 Cấu hình Mô hình")
    model_choice = st.selectbox(
        "Chọn thuật toán huấn luyện:",
        options=["Random Forest", "Decision Tree", "Logistic Regression"],
        help="Chọn thuật toán phân loại dựa trên các mô hình đã thử nghiệm trong notebook."
    )
    
    # Tham số động theo mô hình được lựa chọn
    hyperparams = {}
    with st.expander("Tham số mô hình AI", expanded=True):
        if model_choice == "Random Forest":
            hyperparams['n_estimators'] = st.slider("n_estimators", min_value=10, max_value=300, value=100, step=10, help="Số lượng cây quyết định trong rừng.")
            hyperparams['max_depth'] = st.slider("max_depth", min_value=2, max_value=20, value=10, help="Độ sâu tối đa của cây quyết định.")
            hyperparams['random_state'] = st.number_input("random_state", value=42, step=1, help="Hạt giống ngẫu nhiên để tái hiện kết quả.")
            
        elif model_choice == "Decision Tree":
            hyperparams['criterion'] = st.selectbox("criterion", options=["gini", "entropy", "log_loss"], index=0, help="Tiêu chí đo lường chất lượng phân tách.")
            hyperparams['max_depth'] = st.slider("max_depth", min_value=2, max_value=20, value=5, help="Độ sâu tối đa của cây.")
            hyperparams['random_state'] = st.number_input("random_state", value=42, step=1, help="Hạt giống ngẫu nhiên.")
            
        elif model_choice == "Logistic Regression":
            hyperparams['penalty'] = st.selectbox("penalty (Hình phạt)", options=["l2", "none"], index=0, help="Loại chuẩn hóa sử dụng.")
            hyperparams['C'] = st.slider("C (Inverse regularization)", min_value=0.01, max_value=10.0, value=1.0, step=0.01, help="Hệ số nghịch đảo của cường độ chuẩn hóa.")
            hyperparams['random_state'] = st.number_input("random_state", value=42, step=1, help="Hạt giống ngẫu nhiên.")
    
    st.divider()
    
    # Nút hành động duy nhất để kích hoạt huấn luyện
    train_clicked = st.button("🚀 Huấn luyện Mô hình", type="primary", use_container_width=True, help="Bấm để thực hiện phân tách dữ liệu, tiền xử lý và huấn luyện mô hình đã chọn.")

# 4) HEADER + KIỂM TRA DỮ LIỆU (TP2)
st.title("🛡️ Ứng Dụng Phát Hiện Giao Dịch Gian Lận")
st.caption("Ứng dụng tự động hóa việc phân tích rủi ro tín dụng và phát hiện gian lận dựa trên các thuật toán Học máy từ dữ liệu lịch sử.")

if uploaded_file is None:
    st.info("💡 Vui lòng tải lên tệp dữ liệu (.csv hoặc .xlsx) từ thanh điều hướng bên trái để bắt đầu khởi chạy ứng dụng.")
    st.stop()

# Đã có dữ liệu -> Đọc qua cache chung
df_main = load_data(uploaded_file.read(), uploaded_file.name)
if df_main is None:
    st.error("❌ Không thể đọc file dữ liệu. Vui lòng kiểm tra lại định dạng file.")
    st.stop()

# Kiểm tra các cột bắt buộc
missing_cols = [col for col in FEATURES + [TARGET] if col not in df_main.columns]
if missing_cols:
    st.error(f"❌ Tệp dữ liệu thiếu các cột bắt buộc sau: {', '.join(missing_cols)}")
    st.stop()

st.caption(f"📁 Đang sử dụng tệp dữ liệu: `{uploaded_file.name}` | Tổng số bản ghi: {df_main.shape[0]} dòng, {df_main.shape[1]} cột.")
st.divider()

# 5) KHỐI XỬ LÝ HUẤN LUYỆN KHI BẤM NÚT (Lưu vào session_state)
if train_clicked:
    with st.spinner("🔄 Đang xử lý dữ liệu và huấn luyện mô hình..."):
        # Tách đặc trưng và nhãn
        X = df_main[FEATURES]
        y = df_main[TARGET]
        
        # Chia tập train/test theo notebook
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        
        # Bộ tiền xử lý (Chuẩn hóa scaler)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Khởi tạo mô hình theo lựa chọn
        if model_choice == "Random Forest":
            model = RandomForestClassifier(
                n_estimators=hyperparams['n_estimators'],
                max_depth=hyperparams['max_depth'],
                random_state=hyperparams['random_state']
            )
        elif model_choice == "Decision Tree":
            model = DecisionTreeClassifier(
                criterion=hyperparams['criterion'],
                max_depth=hyperparams['max_depth'],
                random_state=hyperparams['random_state']
            )
        else:
            p = None if hyperparams['penalty'] == "none" else hyperparams['penalty']
            model = LogisticRegression(
                penalty=p,
                C=hyperparams['C'],
                random_state=hyperparams['random_state'],
                max_iter=1000
            )
            
        # Fit mô hình
        model.fit(X_train_scaled, y_train)
        
        # Dự đoán để tính toán chỉ số
        y_pred = model.predict(X_test_scaled)
        y_probs = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
        
        # Lưu trữ vào session_state các đối tượng cần thiết
        st.session_state['trained_model'] = model
        st.session_state['scaler'] = scaler
        st.session_state['model_name'] = model_choice
        st.session_state['metrics'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'y_test': y_test.tolist(),
            'y_pred': y_pred.tolist(),
            'y_probs': y_probs.tolist() if y_probs is not None else None
        }
    st.success(f"🎉 Đã huấn luyện thành công mô hình {model_choice}!")

# 6) BỐ TRÍ NỘI DUNG CHÍNH QUA CÁC TABS
tab_overview, tab_viz, tab_eval, tab_predict = st.tabs([
    "📊 Tổng quan dữ liệu", 
    "📈 Trực quan hóa", 
    "🎯 Kết quả & Kiểm định", 
    "🔮 Sử dụng mô hình"
])

# --- TAB 1: TỔNG QUAN DỮ LIỆU ---
with tab_overview:
    st.subheader("📋 Số liệu thống kê sơ bộ")
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Tổng số dòng (bản ghi)", f"{df_main.shape[0]:,}")
    col_m2.metric("Tổng số cột đặc trưng", f"{len(FEATURES)}")
    col_m3.metric("Tỷ lệ giao dịch rủi ro (Default)", f"{(df_main[TARGET].sum() / len(df_main) * 100):.2f}%")
    
    st.subheader("🔍 Xem trước dữ liệu thô (5 dòng đầu tiên)")
    st.dataframe(df_main.head(), use_container_width=True)
    
    st.subheader("📐 Đặc điểm thống kê các biến mô hình")
    # Trích xuất dataframe thống kê mô tả
    df_desc = df_main[FEATURES + [TARGET]].describe().T
    
    # Định dạng: background_gradient làm nền xanh, set_properties đổi màu chữ (color) của giá trị sang xanh đậm (#0f4c81)
    # set_table_styles cấu hình font-weight cho tiêu đề cột (th) và đổi màu chữ tiêu đề hàng/cột sang xanh trắng đồng bộ
    styled_desc = df_desc.style.background_gradient(cmap="Blues").set_properties(
        **{'color': '#0f4c81', 'font-weight': '600'}
    ).set_table_styles([
        {'selector': 'th', 'props': [('font-weight', 'bold'), ('background-color', '#1e3d59'), ('color', '#ffffff')]},
        {'selector': 'th.row_heading', 'props': [('color', '#0f4c81'), ('font-weight', 'bold')]}
    ])
    st.dataframe(styled_desc, use_container_width=True)

# --- TAB 2: TRỰC QUAN HÓA DỮ LIỆU ---
with tab_viz:
    st.subheader("🎨 Biểu đồ phân phối biến mục tiêu & đặc trưng")
    
    selected_features = st.multiselect(
        "Chọn các biến đặc trưng để hiển thị trực quan cùng biến mục tiêu:",
        options=FEATURES,
        default=FEATURES[:3]
    )
    
    st.markdown("##### Phân phối cấu trúc dữ liệu:")
    
    col_v1, col_v2 = st.columns(2)
    
    with col_v1:
        target_counts = df_main[TARGET].value_counts().reset_index()
        target_counts.columns = [TARGET, 'count']
        target_counts[TARGET] = target_counts[TARGET].map({0: 'Bình thường (0)', 1: 'Gian lận (1)'})
        fig_target = px.bar(target_counts, x=TARGET
