import base64, io
import pandas as pd
import requests
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Explainable X-ray Analysis", layout="wide")
st.title("Explainable Chest X-ray Analysis")
st.warning("Research prototype for decision support only. Not a medical device and "
           "not a diagnosis. A qualified clinician must review every case.")

file = st.file_uploader("Upload a chest X-ray", type=["png", "jpg", "jpeg"])

if file:
    left, right = st.columns(2)
    left.image(file, caption="Uploaded X-ray", use_container_width=True)

    if st.button("Analyze"):
        with st.spinner("Analyzing..."):
            try:
                r = requests.post(API_URL, files={"file": (file.name, file.getvalue(), file.type)}, timeout=120)
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach the backend. Start it first (uvicorn).")
                st.stop()
        if not r.ok:
            st.error(f"Backend error: {r.text}")
            st.stop()

        data = r.json()
        heat = Image.open(io.BytesIO(base64.b64decode(data["heatmap_png_base64"])))
        right.image(heat, caption="Grad-CAM: regions that influenced the prediction",
                    use_container_width=True)

        st.subheader(f"Model suggestion: {data['prediction']}  ({data['confidence']*100:.1f}% confidence)")
        probs = pd.DataFrame({"Finding": list(data["probabilities"].keys()),
                              "Probability": list(data["probabilities"].values())}).set_index("Finding")
        st.bar_chart(probs)
        st.caption("The heatmap shows where the model looked, not proof that its reasoning is "
                   "clinically correct.")