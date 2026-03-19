import streamlit as st
import torch
import cv2
import numpy as np
import io
import pandas as pd
from PIL import Image
from pathlib import Path

# IMPORT
from inference.model_loader import load_model
from inference.Disease_predictor import predict_with_attention
from inference.leaf_model import load_leaf_model
from inference.leaf_predictor import predict_leaf
from treatment.recommender import TreatmentRecommender
from treatment.rag_explainer import RAGExplainer
import database

# CONFIGURATION
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path(__file__).resolve().parent

# Paths
STAGE_A_MODEL_PATH = BASE_DIR / "models" / "leaf_detector.pth"
STAGE_B_MODEL_PATH = BASE_DIR / "models" / "Disease_Detector.pt"
CLASS_MAP_PATH = BASE_DIR / "class_to_idx.json"
TREATMENT_KB_PATH = BASE_DIR / "treatment" / "treatment_kb.csv"

# PAGE SETUP
st.set_page_config(
    page_title="Plant Health Diagnosis Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Database
database.init_db()

if "user" not in st.session_state:
    st.session_state.user = None
if "analyze_clicked" not in st.session_state:
    st.session_state.analyze_clicked = False
if "current_view" not in st.session_state:
    st.session_state.current_view = "New Diagnosis"
if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "login"
if "selected_history_item" not in st.session_state:
    st.session_state.selected_history_item = None

# UI STYLING
st.markdown("""
<style>
.main { background-color: #f4f6f9; }
h1, h2, h3 { font-weight: 700; }

/* Main white card container */
.section-card {
    background: white; padding: 24px; border-radius: 16px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.06); margin-bottom: 28px;
}

/* Badges for severity */
.badge {
    display: inline-block; padding: 6px 16px; border-radius: 999px;
    font-weight: 600; font-size: 0.9rem;
}
.badge-early { background: #e6f4ea; color: #1e7e34; }
.badge-moderate { background: #fff3cd; color: #856404; }
.badge-severe { background: #f8d7da; color: #721c24; }

/* AI Box Style */
.ai-box {
    background: #0f172a; color: #e5e7eb; padding: 24px;
    border-radius: 16px; font-size: 0.95rem; line-height: 1.6;
}

/* Treatment Pills */
.treatment-pill-chemical {
    background-color: #e3f2fd; /* Light Blue */
    padding: 15px 20px;
    border-radius: 8px;
    color: #0d47a1;
    font-size: 0.95rem;
    margin-top: 8px;
    height: 100%;
}
.treatment-pill-organic {
    background-color: #e8f5e9; /* Light Green */
    padding: 15px 20px;
    border-radius: 8px;
    color: #1b5e20;
    font-size: 0.95rem;
    margin-top: 8px;
    height: 100%;
}

div[data-testid="column"] button {
    height: 100%;
    min-height: 45px;
}
.stButton>button { border-radius: 12px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# LOAD MODELS
@st.cache_resource
def load_models():
    stageA = load_leaf_model(STAGE_A_MODEL_PATH, DEVICE)
    stageB, idx_to_class = load_model(STAGE_B_MODEL_PATH, CLASS_MAP_PATH, DEVICE)
    return stageA, stageB, idx_to_class

# AUTHENTICATION FLOW
def login_page():
    st.markdown("<h1 style='text-align: center;'>Crop Disease Detection System Login Page</h1>", unsafe_allow_html=True)
    c_spacer1, c_main, c_spacer2 = st.columns([1, 2, 1])
    
    with c_main:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        if st.session_state.auth_mode == "login":
            st.subheader("Welcome Back")
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pass")
            
            col1, col2 = st.columns([1, 1])
            with col1:
                if st.button("Login", type="primary", width='stretch'):
                    if database.check_user(username, password):
                        st.session_state.user = username
                        st.success(f"Welcome, {username}!")
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")
            with col2:
                if st.button("Create Account", width='stretch'):
                    st.session_state.auth_mode = "register"
                    st.rerun()

        elif st.session_state.auth_mode == "register":
            st.subheader("Create New Account")
            new_user = st.text_input("Username", key="reg_user")
            new_email = st.text_input("Email Address", key="reg_email")
            new_phone = st.text_input("Phone Number", key="reg_phone")
            new_pass = st.text_input("Password", type="password", key="reg_pass")
            confirm_pass = st.text_input("Confirm Password", type="password")
            
            col1, col2 = st.columns([1, 1])
            with col1:
                if st.button("Sign Up", type="primary", width='stretch'):
                    if new_pass != confirm_pass:
                        st.error("Passwords do not match.")
                    elif len(new_pass) < 4:
                        st.error("Password must be at least 4 characters.")
                    elif not new_user:
                        st.error("Username is required.")
                    else:
                        if database.add_user(new_user, new_pass, new_email, new_phone):
                            st.success("Account created! Redirecting...")
                            st.session_state.auth_mode = "login"
                            st.rerun()
                        else:
                            st.error("Username already exists.")
            with col2:
                if st.button("Back to Login", width='stretch'):
                    st.session_state.auth_mode = "login"
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

# MAIN APP
def main_app():
    with st.spinner("Loading AI Engines..."):
        stageA_model, stageB_model, idx_to_class = load_models()
        recommender = TreatmentRecommender(TREATMENT_KB_PATH)
        rag = RAGExplainer()

    # TOP HEADER
    c_title, c_space, c_home, c_hist, c_prof, c_logout = st.columns([3, 1.5, 1, 1, 1, 0.8])
    
    with c_title: 
        st.title("Agri-Diagnosis")

    # 1. HOME BUTTON
    with c_home:
        btn_type = "primary" if st.session_state.current_view == "New Diagnosis" else "secondary"
        if st.button("Home", width='stretch', type=btn_type):
            st.session_state.current_view = "New Diagnosis"
            st.rerun()

    # 2. HISTORY BUTTON
    with c_hist:
        btn_type = "primary" if st.session_state.current_view == "History" else "secondary"
        if st.button("History", width='stretch', type=btn_type):
            st.session_state.current_view = "History"
            st.session_state.selected_history_item = None # Reset selection
            st.rerun()

    # 3. PROFILE BUTTON
    with c_prof:
        btn_type = "primary" if st.session_state.current_view == "Profile" else "secondary"
        if st.button("Profile", width='stretch', type=btn_type):
            st.session_state.current_view = "Profile"
            st.rerun()

    # 4. LOGOUT BUTTON
    with c_logout:
        if st.button("Logout", width='stretch'):
            st.session_state.user = None
            st.session_state.current_view = "New Diagnosis"
            st.session_state.auth_mode = "login"
            st.rerun()

    st.markdown("---") 

    # VIEW: NEW DIAGNOSIS
    if st.session_state.current_view == "New Diagnosis":
        
        with st.sidebar:
            st.subheader("Diagnosis Tools")
            uploaded_file = st.file_uploader("Upload Leaf Image", type=["jpg", "png", "jpeg"])
            
            if uploaded_file:
                st.image(uploaded_file, caption="Image Preview", width='stretch')
                
            leaf_threshold = st.slider("Leaf Detection Sensitivity", 0.3, 0.99, 0.4)
            
            if uploaded_file and st.button("Analyze Image", width='stretch'):
                st.session_state.analyze_clicked = True
            
            st.markdown("---")
            st.info("Important: This tool supports decision making. Final diagnosis should be confirmed by experts.")

        # Main Content
        if not uploaded_file:
            st.info("⬅ Please upload a leaf image from the sidebar to begin.")
        
        elif st.session_state.analyze_clicked:
            image = Image.open(uploaded_file).convert("RGB")
            image_np = np.array(image)
            temp_path = BASE_DIR / "temp.jpg"
            cv2.imwrite(str(temp_path), cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))

            # STAGE A: LEAF VERIFICATION
            with st.spinner("Verifying leaf image..."):
                is_leaf, leaf_prob, _ = predict_leaf(
                    stageA_model,
                    str(temp_path),
                    DEVICE,
                    threshold=leaf_threshold
                )

            if not is_leaf:
                st.error("No plant leaf detected")
                st.write(f"Leaf confidence: **{leaf_prob * 100:.2f}%**")
                st.warning(
                    "The uploaded image does not appear to contain a plant leaf.\n\n"
                    "Please upload a clear image of a plant leaf before analysis."
                )

                st.session_state.analyze_clicked = False
                st.stop()

            st.markdown("### Disease Analysis")
            with st.spinner("Identifying disease symptoms..."):
                result = predict_with_attention(stageB_model, idx_to_class, str(temp_path), DEVICE)
                top_class, top_conf = result["attention"][0]
                kb_entry = recommender.recommend(top_class, top_conf)
                
                # UPDATED SEVERITY LOGIC
                if "healthy" in kb_entry["disease"].lower():
                    severity_level = "Healthy"
                else:
                    severity_level = kb_entry.get("severity", "Moderate")

                # Save to History
                buf = io.BytesIO()
                image.save(buf, format="JPEG", quality=50)
                database.save_prediction(
                    st.session_state.user, 
                    kb_entry["disease"], 
                    kb_entry["confidence"], 
                    severity_level, 
                    buf.getvalue()
                )

            # Display Heatmaps
            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns([1, 1, 0.8])
            
            raw = result["raw_image"]
            cam = result["cam"]
            cam_resized = cv2.resize(cam, (raw.shape[1], raw.shape[0]))
            heatmap = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(raw, 0.55, heatmap, 0.45, 0)

            with c1: st.image(image, caption="Original", width='stretch')
            with c2: st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="Affected Areas", width='stretch')
            with c3:
                st.metric("Disease Identified", kb_entry["disease"])
                st.metric("Confidence", f"{kb_entry['confidence']}%")
                
                # Assign Badge Color
                badge_class = "badge-early" # Default to green
                if severity_level == "Moderate": badge_class = "badge-moderate"
                if severity_level == "Severe": badge_class = "badge-severe"
                
                st.markdown(f"<span class='badge {badge_class}'>Severity: {severity_level}</span>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Treatment & Care
            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            st.subheader("Treatment & Care")
            
            tc1, tc2 = st.columns(2)
            with tc1:
                st.markdown("**Chemical Control**")
                st.markdown(f"""
                <div class="treatment-pill-chemical">
                    {kb_entry['treatment_chemical']}
                </div>
                """, unsafe_allow_html=True)
            
            with tc2:
                st.markdown("**Organic Control**")
                st.markdown(f"""
                <div class="treatment-pill-organic">
                    {kb_entry['treatment_organic']}
                </div>
                """, unsafe_allow_html=True)
            
            st.write("") # Spacer

            with st.expander("Causes, Prevention & Symptoms", expanded=True):
                st.markdown(f"**Root Cause:** {kb_entry.get('cause', 'No cause info available.')}")
                st.markdown(f"**Prevention:** {kb_entry.get('prevention', 'No prevention info available.')}")
                st.markdown(f"**Symptoms:** {kb_entry.get('symptoms', 'No symptoms info available.')}")
                st.markdown(f"**Notes:** {kb_entry.get('notes', 'No additional notes.')}")

            st.markdown("</div>", unsafe_allow_html=True)

            # AI Assistant
            st.markdown("<div class='section-card'><h3>AI Assistant</h3>", unsafe_allow_html=True)
            if st.button("Generate Explanation Report", width='content'):
                with st.spinner("Generating..."):
                    exp = rag.explain(kb_entry, username=st.session_state.user)
                st.markdown(f"<div class='ai-box'>{exp}</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    # VIEW: HISTORY
    elif st.session_state.current_view == "History":
        
        # SUB-VIEW: HISTORY LIST
        if st.session_state.selected_history_item is None:
            c_head, c_dl = st.columns([4, 1])
            with c_head:
                st.markdown("""<div class="section-card"><h1>Analysis History</h1></div>""", unsafe_allow_html=True)
            
            history_df = database.get_history_dataframe(st.session_state.user)
            if not history_df.empty:
                csv = history_df.to_csv(index=False).encode('utf-8')
                with c_dl:
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name=f"{st.session_state.user}_history.csv",
                        mime="text/csv",
                        width='stretch'
                    )
            
            history_data = database.get_user_history(st.session_state.user)
            
            if not history_data:
                st.info("No history found. Go to 'New Diagnosis' to analyze your first leaf!")
            
            for item in history_data:
                rec_id, disease, confidence, severity, timestamp, img_blob = item
                
                display_severity = severity
                if "healthy" in disease.lower():
                    display_severity = "Healthy"
                
                with st.container():
                    st.markdown(f"### {timestamp}")
                    h1, h2, h3 = st.columns([1, 2, 1])
                    with h1:
                        image = Image.open(io.BytesIO(img_blob))
                        st.image(image, width='stretch')
                    with h2:
                        st.write(f"**Disease:** {disease}")
                        st.write(f"**Confidence:** {confidence:.2f}%")
                        
                        badge_color = "green"
                        if display_severity == "Moderate": badge_color = "orange"
                        if display_severity == "Severe": badge_color = "red"
                        
                        st.markdown(f"**Severity:** :{badge_color}[{display_severity}]")
                    with h3:
                        if st.button("View Report", key=f"hist_btn_{rec_id}", width='stretch'):
                            st.session_state.selected_history_item = item
                            st.rerun()
                    st.divider()

        # SUB-VIEW: HISTORY DETAIL REPORT
        else:
            rec_id, disease, confidence, severity, timestamp, img_blob = st.session_state.selected_history_item
            kb_entry = recommender.recommend(disease, float(confidence)/100.0)
            
            if "healthy" in disease.lower():
                severity = "Healthy"

            col_back, col_title = st.columns([1, 4])
            with col_back:
                if st.button("⬅ Back to List", width='stretch'):
                    st.session_state.selected_history_item = None
                    st.rerun()
            with col_title:
                 st.markdown(f"## Historical Report: {timestamp}")

            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            c1, c2 = st.columns([1, 1.5])
            with c1:
                image = Image.open(io.BytesIO(img_blob))
                st.image(image, caption="Original Upload", width='stretch')
            with c2:
                st.metric("Disease Identified", disease)
                st.metric("Confidence", f"{confidence:.2f}%")
                
                badge_class = "badge-early"
                if severity == "Moderate": badge_class = "badge-moderate"
                if severity == "Severe": badge_class = "badge-severe"
                
                st.markdown(f"<span class='badge {badge_class}'>Severity: {severity}</span>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Treatment & Care (History)
            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            st.subheader("Treatment & Care")
            
            tc1, tc2 = st.columns(2)
            with tc1:
                st.markdown("**Chemical Control**")
                st.markdown(f"""
                <div class="treatment-pill-chemical">
                    {kb_entry['treatment_chemical']}
                </div>
                """, unsafe_allow_html=True)
            
            with tc2:
                st.markdown("**Organic Control**")
                st.markdown(f"""
                <div class="treatment-pill-organic">
                    {kb_entry['treatment_organic']}
                </div>
                """, unsafe_allow_html=True)
            
            st.write("") # Spacer

            with st.expander("Causes, Prevention & Symptoms", expanded=True):
                st.markdown(f"**Root Cause:** {kb_entry.get('cause', 'No cause info available.')}")
                st.markdown(f"**Prevention:** {kb_entry.get('prevention', 'No prevention info available.')}")
                st.markdown(f"**Symptoms:** {kb_entry.get('symptoms', 'No symptoms info available.')}")
                st.markdown(f"**Notes:** {kb_entry.get('notes', 'No additional notes.')}")

            st.markdown("</div>", unsafe_allow_html=True)

    # VIEW: PROFILE
    elif st.session_state.current_view == "Profile":
        st.markdown("""<div class="section-card"><h1>User Profile</h1></div>""", unsafe_allow_html=True)
        
        # Get data from database
        current_email, current_phone = database.get_user_profile(st.session_state.user)
        
        email_val = current_email if current_email is not None else ""
        phone_val = current_phone if current_phone is not None else ""

        with st.form("profile_form"):
            col1, col2 = st.columns(2)
            with col1:
                st.text_input("Username", value=st.session_state.user, disabled=True)
                new_email = st.text_input("Email Address", value=email_val)
            with col2:
                st.text_input("Role", value="Farmer / User", disabled=True)
                new_phone = st.text_input("Phone Number", value=phone_val)
            
            submitted = st.form_submit_button("Save Changes", type="primary")
            
            if submitted:
                # Check if fields are empty
                if not new_email.strip() or not new_phone.strip():
                    st.error("Email and Phone Number cannot be empty.")
                else:
                    database.update_user_profile(st.session_state.user, new_email, new_phone)
                    st.success("Profile updated successfully!")
                    st.rerun()

if __name__ == "__main__":
    if st.session_state.user:
        main_app()
    else:
        login_page()