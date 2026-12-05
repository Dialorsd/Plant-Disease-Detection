import streamlit as st
from PIL import Image
from src.predict import load, predict, pretty

st.set_page_config(page_title="Діагностика хвороб рослин", page_icon="🌿")
st.title("🌿 Діагностика хвороб рослин за фото листка")
st.write("Завантажте фото листка — модель визначить рослину та можливу хворобу (38 класів, 14 культур).")


@st.cache_resource
def get_model():
    return load()


model, classes = get_model()
file = st.file_uploader("Фото листка", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file)
    st.image(img, use_container_width=True)
    with st.spinner("Аналізуємо..."):
        results = predict(img, model, classes)

    name, prob = results[0]
    plant, disease = pretty(name)
    if "healthy" in disease.lower():
        st.success(f"**{plant}** — листок здоровий ({prob:.1%})")
    else:
        st.error(f"**{plant}** — виявлено: **{disease}** ({prob:.1%})")

    if prob < 0.6:
        st.warning("Низька впевненість. Зробіть чіткіше фото одного листка на однорідному фоні.")

    st.subheader("Топ-3 варіанти")
    for n, p in results:
        pl, d = pretty(n)
        st.progress(p, text=f"{pl} — {d}: {p:.1%}")

    st.caption("Це допоміжний інструмент, а не заміна агроному.")
