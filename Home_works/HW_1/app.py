import streamlit as st
import pandas as pd
import pickle
from preprocess_func import preprocess_data
from pathlib import Path
Base_dir = Path(__file__).resolve().parent
with open(Base_dir/ "my_model.pickle", "rb") as file:
    loaded_data = pickle.load(file)
    
    
loaded_model = loaded_data['model']
st.set_page_config(
    page_title="Прдсказываем стоимость машины",
    layout="wide"
)
st.title("Прдсказываем стоимость машины")
st.header("Предсказание одной машины:")
st.write("Приложение на основе нашей наилучшей модели")
# Ввод числовых признаков  ["year","km_driven", "mileage", "engine", "max_power"] 

year = st.number_input("Год выпуска автомобиля:",
                       min_value=1983,
                       max_value=2020,
                       value=2014,
                       step=1)


km_driven = st.number_input("Пробег :",
                       min_value=0,
                       max_value=2360457,
                       value=70000
                       )

mileage = st.number_input("Сколько потребляет топлива",
                       min_value=0.0,
                       max_value=42.0,
                       value=19.37
                       )
engine = st.number_input("Объем двигатея:",
                       min_value=624,
                       max_value=3624,
                       value=1248
                       )
max_power = st.number_input("Мощность двигателя:",
                       min_value=0.0,
                       max_value=400.0,
                       value=81.86
                       )



# Ввод категориальных признаков categorical_columns = ['fuel', 'seller_type', 'transmission', 'owner', 'seats']
fuel = st.selectbox(
    "Тип топлива",
    ["Diesel", "Petrol", "CNG", "LPG"]
)
seller_type = st.selectbox(
    "Продавец",
    ["Individual", "Dealer", "Trustmark Dealer"]
)
transmission = st.selectbox(
    "Трансмиссия",
    ["Manual", "Automatic"]
)
owner = st.selectbox(
    "Владельцы",
    ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"]
)

seats = st.selectbox(
    "Количество мест в машине",
    [i for i in range(2, 16)]
)

#Кнопка
if st.button("Предсказать стоимость"):
    
    car_data = {
        "year": year, "km_driven": km_driven, "mileage": mileage, "engine": engine, "max_power": max_power,
        "fuel": fuel, "seller_type": seller_type, "transmission": transmission, "owner": owner, "seats": seats
    }
    data_frame = pd.DataFrame([car_data])
    

    new_df_encoded = preprocess_data(data_frame, loaded_data)

    pred_loaded = loaded_model.predict(new_df_encoded)
    st.success(f"предсказываемая стоимость: {pred_loaded[0]:,.1f} рублей")
    
    
st.header("Предсказание нескольких машин по файлу:")
    
uploaded_file = st.file_uploader(
        "Загрузи, файл с характеристиами автомобилей, если хочешь узнать стоимость)",
        type=["csv"]
        )

if uploaded_file:
    uploaded_df = pd.read_csv(uploaded_file)
    with st.expander("Посмотреть исходный датасет"):
        st.dataframe(uploaded_df)
   
    new_df_uploaded = preprocess_data(uploaded_df, loaded_data)
    pred_uploaded = loaded_model.predict(new_df_uploaded)
    uploaded_df['predicted_price'] = pred_uploaded
    st.dataframe(uploaded_df)
    st.success(f"Обработано автомоблей: {uploaded_df.shape[0]}")
    csv_result = uploaded_df.to_csv(index=False)
    st.download_button(
        label="Download results",
        data=csv_result,
        file_name="predictions.csv",
        mime="text/csv")
weights = loaded_model.named_steps['ridge'].coef_
columns = loaded_data['columns']
weights_df = pd.DataFrame(
        {'Признак': columns,
         'Вес': weights
            
        }
    )
st.header("Коэффициенты модели")                                    
st.dataframe(weights_df)