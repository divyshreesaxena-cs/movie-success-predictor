import streamlit as st
import pickle
import pandas as pd

# load model
model = pickle.load(open("../models/movie_model.pkl", "rb"))

# load columns
columns = pickle.load(open("../models/model_columns.pkl", "rb"))

st.title("🎬 Movie Success Predictor")

# inputs
budget = st.number_input("Budget", value=50000000)
revenue = st.number_input("Revenue", value=100000000)
runtime = st.number_input("Runtime (minutes)", value=120)
popularity = st.number_input("Popularity", value=10.0)
vote_average = st.number_input("Vote Average", value=7.0)
vote_count = st.number_input("Vote Count", value=1000)

language = st.selectbox("Language", ["en", "hi", "fr", "other"])
season = st.selectbox("Release Season", ["Winter", "Spring", "Summer", "Fall"])
budget_cat = st.selectbox("Budget Category", ["Low", "Medium", "High"])
genre = st.selectbox("Genre", ["Action", "Comedy", "Drama", "Thriller", "Romance"])

month = st.slider("Release Month", 1, 12, 7)

# predict button
if st.button("Predict"):
    
    input_dict = {
        'budget': budget,
        'revenue': revenue,
        'runtime': runtime,
        'popularity': popularity,
        'vote_average': vote_average,
        'vote_count': vote_count,
        'original_language': language,
        'release_month': month,
        'release_season': season,
        'budget_category': budget_cat,
        'main_genre': genre
    }
    
    input_df = pd.DataFrame([input_dict])
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=columns, fill_value=0)
    
    prediction = model.predict(input_df)[0]
    
    st.success(f"Prediction: {prediction}")