# Housing Price Prediction Project

This project focuses on predicting the median house value in California districts, using a dataset with various features. It showcases a complete machine learning workflow, from data exploration and preprocessing to model training, evaluation, and selection.

## 📖 Project Overview

The main objective is to build a regression model that accurately predicts the median house value for a given district in California. The project utilizes a classic dataset from the 1990 California census, exploring different machine learning algorithms and techniques to achieve the best possible performance, measured by the Root Mean Squared Error (RMSE).

## 📊 Dataset

The dataset used in this project is the California Housing dataset, which contains data for 20,640 districts in California. Each row represents a district, and the columns include the following features:

longitude: A measure of how far west a house is; a higher value is farther west.

latitude: A measure of how far north a house is; a higher value is farther north.

housing_median_age: Median age of a house within a block; a lower number is a newer building.

total_rooms: Total number of rooms within a block.

total_bedrooms: Total number of bedrooms within a block.

population: Total number of people residing within a block.

households: Total number of households, a group of people residing within a home unit, for a block.

median_income: Median income for households within a block of houses (measured in tens of thousands of US Dollars).

ocean_proximity: Location of the house w.r.t ocean/sea.

The target variable is:

median_house_value: Median house value for households within a block (measured in US Dollars).

## ⚙️ Dependencies

To run this project, you need to have Python installed, along with the following libraries:

NumPy: For numerical operations.

Pandas: For data manipulation and analysis.

Matplotlib and Seaborn: For data visualization.

Scikit-learn: For machine learning tasks, including data preprocessing, model training, and evaluation.

XGBoost: For using the XGBoost regressor model.

Light GBM : For using the lgbm regressor model

Joblib: For saving and loading machine learning models.

Missingno: For visualizing missing data.

## 🤖 Methodology

The project follows a structured approach to building the prediction model:

Data Loading and Initial Exploration: The housing.csv dataset is loaded into a Pandas DataFrame. An initial analysis is performed to understand the data's structure, identify missing values, and examine the statistical summary of the numerical features.

Exploratory Data Analysis (EDA): The notebook includes univariate and bivariate visualizations to understand the distribution of each feature and the relationships between them. This includes histograms to check for skewed distributions and scatter plots to identify correlations, particularly with the target variable, median_house_value.

Data Preprocessing: The total_bedrooms column, which contains missing values, is handled by dropping the corresponding rows. The categorical feature, ocean_proximity, is converted into numerical format using one-hot encoding.

Feature Engineering: The notebook explores the creation of new features from existing ones to potentially improve model performance. This includes creating features like rooms_per_person, bedrooms_per_room, and population_per_household.

Model Training and Selection: Several regression models are trained and evaluated, including:

Linear Regression

Stochastic Gradient Descent (SGD) Regressor

Ridge, Lasso, and ElasticNet Regression

K-Nearest Neighbors (KNN) Regressor

Random Forest Regressor

XGBoost Regressor

lgbm regressor

The models are compared based on their RMSE scores to select the best-performing one.

Hyperparameter Tuning: The best model, which is the XGBoost Regressor, is further optimized by tuning its hyperparameters using GridSearchCV.

Model Evaluation: The final tuned model is evaluated on the test dataset to assess its performance on unseen data.

## 📈 Results

After training and evaluating various models, the lgbm regressor with tuned hyperparameters was found to be the best-performing model. The final evaluation on the test dataset yielded the following result:

RMSE on Test Dataset: $43208.56

This indicates that, on average, the model's predictions for the median house value are off by approximately $43208.56.
