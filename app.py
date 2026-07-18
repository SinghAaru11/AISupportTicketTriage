import streamlit as st
import os
import sys
from pathlib import Path

# Ensure src is in the path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.classifier import predict_ticket, train_models
from src.config import DATASET_PATH, MODEL_DIR

st.set_page_config(page_title="Intelligent Triage Engine", page_icon="🎫", layout="wide")

st.title("🎫 Intelligent Customer Support Triage Engine")
st.markdown("Submit a mock customer support ticket below to see the AI routing in action.")

# Helper to ensure models exist
@st.cache_resource
def load_and_prepare_models():
    if not DATASET_PATH.exists():
        from src.data_generator import generate_mock_data
        generate_mock_data()
    
    # Always train to ensure we have the files
    if not (Path("models/vectorizer.pkl").exists() and Path("models/category_model.pkl").exists()):
         train_models()
    return True

# Initialize models
load_and_prepare_models()

ticket_text = st.text_area("Enter Customer Support Ticket:", height=150, placeholder="E.g., I was double billed for my subscription this month...")

if st.button("Submit Ticket"):
    if ticket_text.strip() == "":
        st.warning("Please enter a ticket message.")
    else:
        with st.spinner("Analyzing ticket..."):
            result = predict_ticket(ticket_text)
            
            if "error" in result:
                st.error(result["error"])
            else:
                st.success("Ticket Processed Successfully!")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("🤖 AI Predictions")
                    st.metric(label="Predicted Category", value=result["category"])
                    
                    # Color coding priorities
                    prio = result["priority"]
                    color = "red" if prio == "High" else "orange" if prio == "Medium" else "green"
                    st.markdown(f"**Predicted Priority:** <span style='color:{color}; font-weight:bold;'>{prio}</span>", unsafe_allow_html=True)
                
                with col2:
                    st.subheader("✉️ Auto-Response Draft")
                    st.info(result["auto_response"])

st.divider()
st.caption("MCA Capstone Project | Natural Language Processing & SVM Classification")
