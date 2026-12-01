# zomato--banglore-restaurant--analysis
day 1-5 AI/ML Regression project
Zomato Bengaluru Restaurant Analysis & Rating Prediction

Project Overview

This project focuses on analyzing restaurants in Bengaluru using the Zomato dataset and predicting restaurant ratings using Machine Learning.

The project uses Exploratory Data Analysis (EDA) to understand restaurant trends, customer preferences, popular cuisines, restaurant locations, and online ordering patterns.

A Random Forest Regressor is used to predict restaurant ratings based on features such as location, cuisine, votes, online ordering availability, and approximate cost.

Objectives

- Analyze restaurant distribution across Bengaluru.
- Identify popular restaurant locations and cuisines.
- Understand the relationship between restaurant ratings and customer votes.
- Analyze online ordering and table booking availability.
- Build a Machine Learning model to predict restaurant ratings.
- Evaluate the model's performance using regression metrics.

Dataset

The dataset contains information about restaurants in Bengaluru, including:

- Restaurant name
- Location
- Restaurant type
- Cuisines
- Online ordering availability
- Table booking availability
- Customer votes
- Restaurant rating
- Approximate cost for two people

Dataset Source: "Zomato Bengaluru Restaurants Dataset – Kaggle" (https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants)

Note: Download the dataset from Kaggle and place the CSV file in the project directory.

Technologies Used

Technology| Purpose
Python| Programming language
Pandas| Data manipulation
NumPy| Numerical operations
Matplotlib| Data visualization
Seaborn| Statistical visualization
Scikit-learn| Machine Learning
Random Forest Regressor| Rating prediction

Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis
4. Feature Selection
5. Data Splitting
6. Model Training
7. Model Evaluation
8. Restaurant Rating Prediction

Machine Learning Model

Algorithm: Random Forest Regressor

Problem Type: Supervised Learning – Regression

The target variable is the restaurant rating ("rate").

The model predicts a numerical rating based on restaurant features.

Features Used

- Online order
- Table booking
- Votes
- Location
- Restaurant type
- Cuisines
- Approximate cost for two people

Evaluation Metrics

- Mean Absolute Error (MAE)
- R² Score

Exploratory Data Analysis

The project includes the following visualizations:

- Top 10 restaurant locations
- Restaurant rating distribution
- Online ordering availability
- Actual vs. predicted restaurant ratings

Installation

Clone the repository:

git clone https://github.com/YOUR_USERNAME/zomato-bengaluru-analysis.git

Navigate to the project directory:

cd zomato-bengaluru-analysis

Install the required libraries:

pip install pandas numpy matplotlib seaborn scikit-learn

How to Run

1. Download the Zomato Bengaluru dataset from Kaggle.
2. Place the dataset in the project folder.
3. Ensure the CSV filename matches the filename used in the Python code.
4. Open the Python script or Jupyter Notebook.
5. Run the code to perform data analysis and train the model.
6. View the visualizations and model evaluation results.

Project Structure

zomato-bengaluru-analysis/
│
├── zomato.csv
├── zomato_analysis.py
├── README.md
└── requirements.txt

Results

The project generates:

- Restaurant location analysis
- Cuisine and rating insights
- Online ordering analysis
- Restaurant rating predictions
- Model evaluation metrics

The trained model can be used to estimate restaurant ratings based on the selected features.

Future Improvements

- Develop a restaurant recommendation system.
- Create an interactive dashboard using Streamlit.
- Improve model performance through hyperparameter tuning.
- Include additional features such as restaurant reviews and cuisine popularity.
- Deploy the Machine Learning model as a web application.
