# Plant Disease Detection

Сервіс, що за фотографією листка визначає культуру та хворобу за допомогою згорткової нейронної мережі (CNN).

Датасет: [PlantVillage (Kaggle)](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) — ~54 000 фото, 14 культур, 38 класів.
## Структура
```
notebooks/research.ipynb   EDA, препроцесинг, моделювання, оцінювання
src/config.py              шляхи та гіперпараметри
src/data.py                завантаження даних, аугментація
src/model.py               baseline CNN, MobileNetV2
src/train.py               навчання
src/predict.py             інференс
app.py                     Streamlit-прототип
docs/                      план проєкту, презентація
```
Інференс з консолі: `python -m src.predict leaf.jpg`
## Запуск
```bash
pip install -r requirements.txt
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data --unzip
python -m src.train
streamlit run app.py
```
## Результати
| Модель | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|
| Baseline CNN | _заповнити_ | _заповнити_ | _заповнити_ |
| MobileNetV2 + fine-tune | _заповнити_ | _заповнити_ | _заповнити_ |
## Команда
| Учасник | Роль |
|---|---|
| _ім'я_ | Дослідження даних, ноутбук, моделювання |
| _ім'я_ | Python-скрипти `../../../../../Downloads/tm3_app-docs(3) (3)/tm3_app-docs/release/src`, пайплайн навчання |
| _ім'я_ | Streamlit-застосунок, документація, презентація |
