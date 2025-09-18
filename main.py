# Import the Libraries
import numpy as np
import pandas as pd
import joblib
import os
from fastapi import FastAPI
import uvicorn

# the function I craeted to process the data in utils.py
from utils import preprocess_new

# Loading the Model
model = joblib.load('model_lgbm.pkl')

# Intialize the FastAPI APP
app = FastAPI(debug=True)


# Routing
@app.get('/')
def home():
    return {"message": "Welcome to the House Price Prediction API by Muaz Attia"}


# Routing for Prediction
@app.get('/predict')
def predict_prices(longitude: float, latitude: float, housing_median_age: float, total_rooms: float, total_bedrooms: float, population: float, households: float, median_income: float, ocean_proximity: str):

    # Concatenate all inputs into a single array
    X_new = [longitude, latitude, housing_median_age, total_rooms,
             total_bedrooms, population, households, median_income, ocean_proximity]

    # Preprocess the input data
    processed_data = preprocess_new(X_new)

    # Make prediction using the loaded model
    prediction = model.predict(processed_data)

    return {f'The predicted median house value is': f'{prediction[0]:.2f} USD'}


# Run through the terminal
if __name__ == "__main__":
    uvicorn.run(app, host='127.0.0.1', port=8002)
