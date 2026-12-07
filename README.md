
# Bike Sharing Demand Prediction

## 1. Project Overview

This project uses machine learning to predict hourly bike sharing demand based on weather conditions, time, season, and other environmental factors.

An interactive web application was developed using Streamlit to allow users to enter input parameters and obtain predicted bike rental demand.

## 2. Dataset

- Dataset: Bike Sharing Dataset
- Data file: hour.csv
- Total samples: 17,379
- Original variables: 17
- Input features: 12
- Missing values: 0
- Target variable: cnt

## 3. Methodology

- Data preprocessing
- Feature selection
- Training and testing data separation
- Machine learning model training
- Model performance evaluation
- Data visualization
- Interactive web application development

## 4. Model Performance

| Metric | Result |
|---|---:|
| MAE | 44.99 |
| RMSE | 69.56 |
| R2 Score | 0.9005 |

The model explains approximately 90.05% of the variance in bike rental demand in the test dataset.

## 5. Data Visualization

The project includes four visualizations:

- Actual vs Predicted
- Feature Importance
- Hourly Rental Demand
- Error Distribution

## 6. Technologies Used

- Python 3.13
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## 7. How to Run

Install the required libraries:

    python -m pip install -r requirements.txt

Train the model if necessary:

    python train.py

Launch the web application:

    python -m streamlit run app.py --server.headless true --browser.gatherUsageStats false --server.address 127.0.0.1

Open the following address in a browser:

    http://localhost:8501

## 8. Conclusion

The results suggest that time and temperature are important factors in predicting bike sharing demand. This system may help bike sharing operators improve bicycle allocation and resource management.
