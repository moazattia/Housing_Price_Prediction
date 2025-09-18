# Import the Libraries
import numpy as np
import pandas as pd

import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Read the CSV file using pandas
FILE_PATH = os.path.join(os.getcwd(), "housing.csv")
df = pd.read_csv(FILE_PATH)

# Replace the  (<1H OCEAN) to (1H OCEAN) -- will cause ane errors in Deploymnet
df['ocean_proximity'] = df['ocean_proximity'].replace('<1H OCEAN', '1H OCEAN')

# Feature Extraction --> Add the new column to the main DF
df['rooms_per_household'] = df['total_rooms'] / df['households']
df['bedrooms_per_rooms'] = df['total_bedrooms'] / df['total_rooms']
df['population_per_household'] = df['population'] / df['households']

# Split the whole Dataset to Feature & Target
X = df.drop(columns=['median_house_value'], axis=1)  # Features
y = df['median_house_value']  # target

# the same Random_state (take care)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, shuffle=True, random_state=42)

# Separete the columns according to type (numerical or categorical)
num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(include='object').columns.tolist()

# Pipline for Numerical Columns
numeric_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Pipline for Categorical Columns
categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine both Pipelines using ColumnTransformer
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_pipeline, num_cols),
    ('cat', categorical_pipeline, cat_cols)
])


# Fit
X_train_final = preprocessor.fit_transform(X_train)


def preprocess_new(X_new):
    # Define feature names (same order you used during training)
    feature_names = [
        "longitude", "latitude", "housing_median_age", "total_rooms",
        "total_bedrooms", "population", "households", "median_income", "ocean_proximity"
    ]

    # Ensure input is 2D by wrapping in a list and building a DataFrame
    df = pd.DataFrame([X_new], columns=feature_names)

    # To float
    df['longitude'] = df['longitude'].astype(float)
    df['latitude'] = df['latitude'].astype(float)
    df['housing_median_age'] = df['housing_median_age'].astype(float)
    df['total_rooms'] = df['total_rooms'].astype(float)
    df['total_bedrooms'] = df['total_bedrooms'].astype(float)
    df['population'] = df['population'].astype(float)
    df['households'] = df['households'].astype(float)
    df['median_income'] = df['median_income'].astype(float)

    # Feature Extraction --> Add the new column to the main DF
    df['rooms_per_household'] = df['total_rooms'] / df['households']
    df['bedrooms_per_rooms'] = df['total_bedrooms'] / df['total_rooms']
    df['population_per_household'] = df['population'] / df['households']

    # transform using the pipeline
    X_processed = preprocessor.transform(df)
    return X_processed
