import streamlit as st
from PIL import Image
from src.predict import load, predict, pretty

st.title("Plant Disease Detection")

model, classes = load()
file = st.file_uploader("Завантажте фото листка", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file)
    st.image(img)
    results = predict(img, model, classes)
    st.subheader("Топ-3 варіанти")
    for name, p in results:
        plant, disease = pretty(name)
        st.progress(p, text=f"{plant} — {disease}: {p:.1%}")
