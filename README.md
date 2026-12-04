# Plant Disease Detection

Сервіс, що за фотографією листка визначає культуру та хворобу за допомогою згорткової нейронної мережі (CNN).

Датасет: [PlantVillage (Kaggle)](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) — ~54 000 фото, 14 культур, 38 класів.
## Запуск
```bash
pip install -r requirements.txt
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data --unzip
python -m src.train
streamlit run app.py
```
## TODO
- [ ] аналіз викидів
- [ ] аугментація
- [ ] transfer learning
- [ ] метрики (F1, confusion matrix)
- [ ] покращити інтерфейс
