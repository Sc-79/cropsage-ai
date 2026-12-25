import requests
import pandas as pd
import plotly.express as px
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="CropSage AI", page_icon="🌱", layout="wide")

st.title("🌱 CropSage AI — Smart Crop Recommendation")
st.markdown("মাটি ও আবহাওয়ার ৭টি প্যারামিটার দিয়ে সেরা ফসল নির্ণয় করুন (Powered by Random Forest + FastAPI)।")

with st.sidebar:
    st.header("🧪 Soil & Weather Inputs")
    N = st.slider("Nitrogen (N)", 0, 140, 90)
    P = st.slider("Phosphorus (P)", 5, 145, 42)
    K = st.slider("Potassium (K)", 5, 205, 43)
    temperature = st.slider("Temperature (°C)", 8.0, 45.0, 20.8)
    humidity = st.slider("Humidity (%)", 14.0, 100.0, 82.0)
    ph = st.slider("Soil pH", 3.5, 9.5, 6.5)
    rainfall = st.slider("Rainfall (mm)", 20.0, 300.0, 202.9)

    predict_btn = st.button("🌾 Recommend Best Crop", use_container_width=True)

col1, col2 = st.columns([1.2, 1])

with col1:
    if predict_btn:
        payload = {
            "N": N, "P": P, "K": K,
            "temperature": temperature, "humidity": humidity,
            "ph": ph, "rainfall": rainfall
        }
        try:
            res = requests.post(f"{API_URL}/predict", json=payload)
            if res.status_code == 200:
                result = res.json()
                st.success(f"### Recommended Crop: **{result['best_crop'].upper()}**")
                st.metric("Confidence Score", f"{result['confidence']}%")

                st.subheader("Top 3 Suitable Crops")
                top_df = pd.DataFrame(result["top_3_recommendations"])
                fig_top = px.bar(
                    top_df, x="confidence", y="crop", orientation="h",
                    text="confidence", color="confidence",
                    color_continuous_scale="Greens",
                    labels={"confidence": "Confidence (%)", "crop": "Crop"}
                )
                fig_top.update_layout(yaxis=dict(autorange="reversed"), height=280)
                st.plotly_chart(fig_top, use_container_width=True)
            else:
                st.error(f"API Error: {res.text}")
        except Exception as e:
            st.error(f"FastAPI সার্ভারে কানেক্ট করা যায়নি! ({e})")
    else:
        st.info("বাম পাশের স্লাইডার থেকে মাটির তথ্য সেট করে **Recommend Best Crop** বাটনে ক্লিক করো।")

with col2:
    st.subheader("📊 Feature Importance (Global)")
    try:
        imp_res = requests.get(f"{API_URL}/feature-importance")
        if imp_res.status_code == 200:
            imp_data = imp_res.json()
            imp_df = pd.DataFrame(
                list(imp_data.items()), columns=["Feature", "Importance"]
            ).sort_values("Importance", ascending=True)
            fig_imp = px.bar(
                imp_df, x="Importance", y="Feature", orientation="h",
                color="Importance", color_continuous_scale="YlGn"
            )
            fig_imp.update_layout(height=360)
            st.plotly_chart(fig_imp, use_container_width=True)
    except Exception:
        st.caption("Feature importance দেখতে আগে FastAPI সার্ভার চালু করো।")