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
    page_title="Hệ Thống Phát Hiện Giao Dịch Gian Lận tai Agribank",
    page_icon="🍿"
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
st.title("🛡️ Hệ Thống Phát Hiện Giao Dịch Gian Lận tại Agribank")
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
            # Sửa đổi giá trị penalty phù hợp với Scikit-learn phiên bản mới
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
    # Chỉ mô tả các biến đưa vào mô hình X và y
    st.dataframe(df_main[FEATURES + [TARGET]].describe().T, use_container_width=True)

# --- TAB 2: TRỰC QUAN HÓA DỮ LIỆU ---
with tab_viz:
    st.subheader("🎨 Biểu đồ phân phối biến mục tiêu & đặc trưng")
    
    # Thiết lập đa lựa chọn biến đặc trưng để vẽ (mặc định chọn 3 biến đầu tiên)
    selected_features = st.multiselect(
        "Chọn các biến đặc trưng để hiển thị trực quan cùng biến mục tiêu:",
        options=FEATURES,
        default=FEATURES[:3]
    )
    
    # Tạo lưới biểu đồ
    st.markdown("##### Phân phối cấu trúc dữ liệu:")
    
    # Hàng 1: Biến mục tiêu và Biến đặc trưng 1
    col_v1, col_v2 = st.columns(2)
    
    with col_v1:
        # Biến mục tiêu default (Phân loại)
        target_counts = df_main[TARGET].value_counts().reset_index()
        target_counts.columns = [TARGET, 'count']
        target_counts[TARGET] = target_counts[TARGET].map({0: 'Bình thường (0)', 1: 'Gian lận (1)'})
        fig_target = px.bar(target_counts, x=TARGET, y='count', color=TARGET,
                            title="Phân phối biến mục tiêu (default)", 
                            labels={'count': 'Số lượng giao dịch'},
                            color_discrete_map={'Bình thường (0)': '#2ecc71', 'Gian lận (1)': '#e74c3c'})
        st.plotly_chart(fig_target, use_container_width=True)
        
    with col_v2:
        if len(selected_features) > 0:
            feat = selected_features[0]
            fig_f1 = px.histogram(df_main, x=feat, color=TARGET, marginal="box",
                                  title=f"Phân phối tần suất của biến {feat}",
                                  barmode="overlay", color_discrete_sequence=['#2ecc71', '#e74c3c'])
            st.plotly_chart(fig_f1, use_container_width=True)

    # Hàng 2: Biến đặc trưng 2 và Biến đặc trưng 3 (nếu có chọn)
    col_v3, col_v4 = st.columns(2)
    with col_v3:
        if len(selected_features) > 1:
            feat = selected_features[1]
            fig_f2 = px.histogram(df_main, x=feat, color=TARGET, marginal="box",
                                  title=f"Phân phối tần suất của biến {feat}",
                                  barmode="overlay", color_discrete_sequence=['#2ecc71', '#e74c3c'])
            st.plotly_chart(fig_f2, use_container_width=True)
            
    with col_v4:
        if len(selected_features) > 2:
            feat = selected_features[2]
            fig_f3 = px.histogram(df_main, x=feat, color=TARGET, marginal="box",
                                  title=f"Phân phối tần suất của biến {feat}",
                                  barmode="overlay", color_discrete_sequence=['#2ecc71', '#e74c3c'])
            st.plotly_chart(fig_f3, use_container_width=True)

# --- TAB 3: KẾT QUẢ HUẤN LUYỆN & KIỂM ĐỊNH MÔ HÌNH ---
with tab_eval:
    st.subheader("🎯 Đánh giá hiệu năng mô hình trên tập kiểm định")
    
    if 'trained_model' not in st.session_state:
        st.info("💡 Chưa có thông tin kiểm định. Vui lòng thiết lập tham số ở Sidebar bên trái và bấm nút **[🚀 Huấn luyện Mô hình]**.")
    else:
        metrics = st.session_state['metrics']
        model_name = st.session_state['model_name']
        
        st.markdown(f"#### Mô hình đang hiển thị kết quả: **{model_name}**")
        
        # Chỉ tiêu vô hướng dạng métric
        c_m1, c_m2, c_m3, c_m4 = st.columns(4)
        c_m1.metric("Accuracy (Độ chính xác tổng thể)", f"{metrics['accuracy']:.4f}")
        c_m2.metric("Precision (Độ chính xác mô hình)", f"{metrics['precision']:.4f}")
        c_m3.metric("Recall (Độ phủ/Nhạy)", f"{metrics['recall']:.4f}")
        c_m4.metric("F1-Score", f"{metrics['f1']:.4f}")
        
        st.divider()
        
        col_g1, col_g2 = st.columns(2)
        
        with col_g1:
            st.markdown("##### Ma trận nhầm lẫn (Confusion Matrix)")
            cm = confusion_matrix(metrics['y_test'], metrics['y_pred'])
            
            # Vẽ Confusion Matrix bằng Plotly Heatmap
            z = cm
            x_labels = ['Dự báo Bình thường (0)', 'Dự báo Gian lận (1)']
            y_labels = ['Thực tế Bình thường (0)', 'Thực tế Gian lận (1)']
            
            fig_cm = px.imshow(z, x=x_labels, y=y_labels, text_auto=True,
                               color_continuous_scale='Blues',
                               title="Ma trận tương quan kết quả dự báo")
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cm, use_container_width=True)
            
        with col_g2:
            st.markdown("##### Đường cong ROC (Receiver Operating Characteristic)")
            if metrics['y_probs'] is not None:
                fpr, tpr, _ = roc_curve(metrics['y_test'], metrics['y_probs'])
                roc_auc = auc(fpr, tpr)
                
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC Curve (AUC = {roc_auc:.4f})', line=dict(color='darkorange', width=2)))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Dự đoán ngẫu nhiên', line=dict(color='navy', width=2, dash='dash')))
                
                fig_roc.update_layout(
                    title='Đường cong ROC-AUC',
                    xaxis_title='Tỷ lệ Dương tính giả (False Positive Rate)',
                    yaxis_title='Tỷ lệ Dương tính thật (True Positive Rate)',
                    xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1.05]),
                    legend=dict(x=0.5, y=0.1)
                )
                st.plotly_chart(fig_roc, use_container_width=True)
            else:
                st.warning("Mô hình được chọn không hỗ trợ xuất xác suất phân lớp để vẽ ROC Curve.")

# --- TAB 4: SỬ DỤNG MÔ HÌNH ---
with tab_predict:
    st.subheader("🔮 Dự báo rủi ro gian lận cho dữ liệu mới")
    
    if 'trained_model' not in st.session_state:
        st.info("💡 Tính năng này yêu cầu mô hình phải được huấn luyện trước. Vui lòng bấm nút **[🚀 Huấn luyện Mô hình]** tại thanh Sidebar.")
    else:
        model = st.session_state['trained_model']
        scaler = st.session_state['scaler']
        
        mode = st.radio("Chọn phương thức nhập dữ liệu đầu vào:", options=["Nhập trực tiếp từng bản ghi", "Tải tệp danh sách hàng loạt (X_test)"])
        
        if mode == "Nhập trực tiếp từng bản ghi":
            st.markdown("##### Điền các thông số giao dịch tài chính bên dưới:")
            
            # Khởi tạo form nhập dữ liệu
            with st.form("single_prediction_form"):
                cols_form = st.columns(4)
                input_data = {}
                
                # Tạo tự động widget cho 14 biến X
                for idx, feat in enumerate(FEATURES):
                    # Tính toán giá trị mặc định dựa vào tập dữ liệu thô (Dùng Trung vị)
                    default_val = float(df_main[feat].median())
                    min_val = float(df_main[feat].min())
                    max_val = float(df_main[feat].max())
                    
                    col_idx = idx % 4
                    with cols_form[col_idx]:
                        input_data[feat] = st.number_input(
                            f"Thông số {feat}", 
                            min_value=min_val - abs(min_val)*0.5,
                            max_value=max_val + abs(max_val)*0.5,
                            value=default_val,
                            format="%.6f",
                            help=f"Nhập chỉ số cho đặc trưng {feat}."
                        )
                
                submit_pred = st.form_submit_button("🔍 Tiến hành Dự báo", type="primary")
                
            if submit_pred:
                # Chuyển đổi dữ liệu sang dạng DataFrame
                df_input = pd.DataFrame([input_data])
                
                # Áp dụng bộ tiền xử lý chuẩn hóa scaler từ phiên huấn luyện trước
                df_input_scaled = scaler.transform(df_input)
                
                # Dự báo kết quả rủi ro
                pred_class = model.predict(df_input_scaled)[0]
                
                st.subheader("📝 Kết quả phân loại rủi ro:")
                if pred_class == 1:
                    st.error("🚨 CẢNH BÁO: Giao dịch này có dấu hiệu RỦI RO / GIAN LẬN CAO (Hệ thống khuyến nghị tạm khóa/kiểm tra thêm).")
                else:
                    st.success("✅ AN TOÀN: Giao dịch có chỉ số bình thường, độ tin cậy an toàn cao.")
                    
                if hasattr(model, "predict_proba"):
                    pred_prob = model.predict_proba(df_input_scaled)[0]
                    col_res1, col_res2 = st.columns(2)
                    col_res1.metric("Xác suất an toàn (0)", f"{pred_prob[0]*100:.2f}%")
                    col_res2.metric("Xác suất rủi ro gian lận (1)", f"{pred_prob[1]*100:.2f}%")
                    
        elif mode == "Tải tệp danh sách hàng loạt (X_test)":
            st.markdown("##### Tải lên tệp danh sách chứa các cột kiểm định giống cấu trúc định dạng biến đầu vào:")
            st.caption("Yêu cầu tệp dữ liệu tải lên phải chứa đầy đủ các cột đặc trưng: `X_1` đến `X_14`.")
            
            bulk_file = st.file_uploader("Chọn file dữ liệu cần chấm điểm rủi ro hàng loạt", type=["csv", "xlsx"])
            
            if bulk_file is not None:
                df_bulk = pd.read_csv(bulk_file) if bulk_file.name.endswith('.csv') else pd.read_excel(bulk_file)
                
                # Kiểm tra schema của file đầu vào mới
                missing_bulk_cols = [c for c in FEATURES if c not in df_bulk.columns]
                
                if missing_bulk_cols:
                    st.error(f"❌ File tải lên không đúng cấu trúc định dạng. Thiếu các cột đặc trưng: {', '.join(missing_bulk_cols)}")
                else:
                    # Lấy đúng tập biến đầu vào
                    X_bulk = df_bulk[FEATURES]
                    
                    # Tiến hành chuẩn hóa dữ liệu hàng loạt
                    X_bulk_scaled = scaler.transform(X_bulk)
                    
                    # Dự đoán hàng loạt
                    bulk_preds = model.predict(X_bulk_scaled)
                    
                    # Gán thêm cột kết quả dự đoán vào tệp hiển thị cho người dùng
                    df_result = df_bulk.copy()
                    df_result['Du_Bao_Rui_Ro'] = bulk_preds
                    if hasattr(model, "predict_proba"):
                        df_result['Xac_Suat_Gian_Lan_(%)'] = np.round(model.predict_proba(X_bulk_scaled)[:, 1] * 100, 2)
                    
                    st.success(f"⚡ Đã xử lý thành công dự báo rủi ro cho {len(df_result)} bản ghi giao dịch!")
                    
                    # Đưa vào khung cuộn gọn hiển thị kết quả
                    with st.container(height=350):
                        st.dataframe(df_result, use_container_width=True)
                    
                    # Cho phép tải xuống kết quả dưới dạng CSV
                    csv_buffer = io.StringIO()
                    df_result.to_csv(csv_buffer, index=False, encoding='utf-8-sig')
                    csv_data = csv_buffer.getvalue()
                    
                    st.download_button(
                        label="📥 Tải xuống tệp kết quả dự báo (.CSV)",
                        data=csv_data,
                        file_name="ket_qua_du_bao_gian_lan.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
