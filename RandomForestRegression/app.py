import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------------------------------
# CREATE FOLDERS
# ---------------------------------------------------

os.makedirs("data", exist_ok=True)

os.makedirs("models", exist_ok=True)

# ---------------------------------------------------
# PAGE TITLE
# ---------------------------------------------------

st.title("Random Forest Regressor Application")

st.write("House Price Prediction using Random Forest Regression")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

housing = fetch_california_housing()

df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Price"] = housing.target

# Save dataset

df.to_csv("data/housing.csv", index=False)

# ---------------------------------------------------
# DISPLAY DATASET
# ---------------------------------------------------

st.subheader("Dataset")

st.dataframe(df.head())

# ---------------------------------------------------
# FEATURES AND TARGET
# ---------------------------------------------------

X = df.drop("Price", axis=1)

y = df["Price"]

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------
# FEATURE SCALING
# ---------------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# Save scaler

pickle.dump(
    scaler,
    open("models/scaler.pkl", "wb")
)

# ---------------------------------------------------
# RANDOM FOREST REGRESSOR
# ---------------------------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Save model

pickle.dump(
    model,
    open("models/rf_regressor.pkl", "wb")
)

# ---------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------

predictions = model.predict(X_test)

mse = mean_squared_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

st.subheader("Model Performance")

st.write(f"Mean Squared Error : {mse:.2f}")

st.write(f"R2 Score : {r2:.2f}")

# ---------------------------------------------------
# USER INPUTS
# ---------------------------------------------------

st.subheader("Enter House Details")

MedInc = st.slider(
    "Median Income",
    0.0,
    15.0,
    3.0
)

HouseAge = st.slider(
    "House Age",
    1.0,
    50.0,
    20.0
)

AveRooms = st.slider(
    "Average Rooms",
    1.0,
    15.0,
    5.0
)

AveBedrms = st.slider(
    "Average Bedrooms",
    0.5,
    5.0,
    1.0
)

Population = st.slider(
    "Population",
    100.0,
    10000.0,
    1000.0
)

AveOccup = st.slider(
    "Average Occupancy",
    1.0,
    10.0,
    3.0
)

Latitude = st.slider(
    "Latitude",
    32.0,
    42.0,
    34.0
)

Longitude = st.slider(
    "Longitude",
    -125.0,
    -114.0,
    -118.0
)

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

if st.button("Predict Price"):

    input_data = np.array([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]])

    # Scale input

    input_data = scaler.transform(input_data)

    # Prediction

    prediction = model.predict(input_data)

    st.success(
        f"Predicted House Price : {prediction[0]:.2f}"
    )

# ---------------------------------------------------
# ACTUAL VS PREDICTED GRAPH
# ---------------------------------------------------

st.subheader("Actual vs Predicted Prices")

fig, ax = plt.subplots(figsize=(8,5))

ax.scatter(
    y_test,
    predictions
)

ax.set_xlabel("Actual Prices")

ax.set_ylabel("Predicted Prices")

ax.set_title("Random Forest Regression")

st.pyplot(fig)