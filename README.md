# House Price Prediction Using Machine Learning

## Project Description
This project predicts house prices using Machine Learning and a Random Forest Regression algorithm.

The application is developed using Python and Streamlit.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Joblib
- Streamlit

## Dataset
Boston Housing Dataset

- Total Records: 506
- Input Features: 13
- Target Variable: MEDV

## Machine Learning Model
Random Forest Regressor

## Model Evaluation
- MAE: 2.047
- MSE: 8.226
- RMSE: 2.868
- R2 Score: 0.888

## Project Files
- train_model.py
- app.py
- house_price_model.pkl
- BostonHousingData.csv
- requirements.txt

## How to Run

1. Install the required packages:

   pip install -r requirements.txt

2. Train the model:

   python train_model.py

3. Run the Streamlit application:

   streamlit run app.py

## Output
The application accepts 13 house-related features and predicts the estimated house price.