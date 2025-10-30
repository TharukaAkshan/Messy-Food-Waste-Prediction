import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Load trained model
model = joblib.load(r'D:\04_Personal_Files\Python\Messy Food Waste Prediction\RandomForest_model.pkl')
df = pd.read_csv(r'D:\04_Personal_Files\Python\Messy Food Waste Prediction\test.csv')

# Preprocessing function
def preprocess_data(df):
    df = df.fillna(0)  # Fill missing values with 0
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    # Encode categorical columns
    label_encoder = LabelEncoder()
    for col in categorical_cols:
        df[col] = label_encoder.fit_transform(df[col].astype(str))
    
    return df

# Streamlit UI
st.markdown("""<h1 style='text-align: center; color: white;'>Messy Food Waste Prediction</h1>""", unsafe_allow_html=True)
st.divider()

# Drop unnecessary columns
df = df.drop(columns=['ID', 'date'], errors='ignore')

# User inputs
data_input = {}
columns = df.columns.tolist()
num_cols_per_row = 3
cols = st.columns(num_cols_per_row)

for i, col_name in enumerate(columns):
    with cols[i % num_cols_per_row]:
        data_input[col_name] = st.text_input(col_name)

st.divider()

# Prediction button
if st.button("Get Prediction", use_container_width=True):
    input_df = pd.DataFrame([data_input])
    processed_df = preprocess_data(input_df)
    prediction = model.predict(processed_df)[0]
    
    st.markdown(f"""<h2 style='text-align: center; color: green;'>{prediction}</h2>""", unsafe_allow_html=True)