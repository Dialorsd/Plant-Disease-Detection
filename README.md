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
Файли моделі `models/model.keras` і `models/classes.json` не зберігаються в репозиторії: їх створює `python -m src.train` або останні комірки ноутбука.

## Результати
Оцінка на тестовій вибірці (5 421 фото, які модель не бачила під час навчання).

| Модель | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|
| Baseline CNN | 0.662 | — | — |
| MobileNetV2 + fine-tune | 0.953 | 0.945 | 0.9994 |

Найчастіші помилки: схожі хвороби кукурудзи (північна пляма та сіра плямистість) і томатів (Leaf Mold та павутинний кліщ).

## Команда
| Учасник | Роль |
|---|---|
| Vlad (Dialorsd) | Дослідження даних, ноутбук, моделювання |
| Mykhailo Pykalo | Python-скрипти `src/`, пайплайн навчання |
| greqit | Streamlit-застосунок, документація, презентація |
