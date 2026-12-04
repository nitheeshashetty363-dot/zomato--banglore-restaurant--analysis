
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(
    page_title="Zomato Restaurant Analysis",
    page_icon="🍽️",
    layout="wide"
)

st.title("🍽️ Zomato Restaurant Analysis")
st.write("Restaurant Analysis and Rating Prediction using Machine Learning")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("C:\\Users\\Dell\\Downloads\\archive.zip")

    df["rate"] = pd.to_numeric(
        df["rate"].astype(str).str.split("/").str[0],
        errors="coerce"
    )

    df["approx_cost(for two people)"] = pd.to_numeric(
        df["approx_cost(for two people)"]
        .astype(str).str.replace(",", ""),
        errors="coerce"
    )

    df["votes"] = pd.to_numeric(df["votes"], errors="coerce")

    return df

df = load_data()

# Clean data
df = df.dropna(subset=["rate", "location", "cuisines"])
df = df[df["rate"] > 0]

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    ["Dashboard", "Rating Prediction"]
)

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.header("📊 Restaurant Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Restaurants", len(df))

    col2.metric(
        "Average Rating",
        round(df["rate"].mean(), 2)
    )

    col3.metric(
        "Total Locations",
        df["location"].nunique()
    )

    st.divider()

    st.subheader("Restaurant Rating Distribution")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df["rate"], bins=20, kde=True, ax=ax)
    ax.set_xlabel("Restaurant Rating")
    ax.set_ylabel("Number of Restaurants")
    st.pyplot(fig)

    st.subheader("Top 10 Restaurant Locations")

    location_data = df["location"].value_counts().head(10)

    fig, ax = plt.subplots(figsize=(10, 5))
    location_data.plot(kind="bar", ax=ax)
    ax.set_xlabel("Location")
    ax.set_ylabel("Number of Restaurants")
    plt.xticks(rotation=45)
    st.pyplot(fig)

    st.subheader("Online Order Availability")

    fig, ax = plt.subplots()
    df["online_order"].value_counts().plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax
    )
    ax.set_ylabel("")
    st.pyplot(fig)

    st.subheader("Average Cost vs Rating")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.scatterplot(
        data=df,
        x="approx_cost(for two people)",
        y="rate",
        ax=ax
    )

    ax.set_xlabel("Approximate Cost for Two People")
    ax.set_ylabel("Restaurant Rating")

    st.pyplot(fig)

    st.subheader("Restaurant Dataset")

    st.dataframe(df.head(100))

# ---------------- RATING PREDICTION ----------------

elif page == "Rating Prediction":

    st.header("🤖 Restaurant Rating Prediction")

    st.write("Enter restaurant details to predict its rating.")

    features = [
        "location",
        "cuisines",
        "online_order",
        "book_table",
        "approx_cost(for two people)",
        "votes"
    ]

    target = "rate"

    model_data = df[features + [target]].dropna()

    X = model_data[features]
    y = model_data[target]

    categorical_features = [
        "location",
        "cuisines",
        "online_order",
        "book_table"
    ]

    numerical_features = [
        "approx_cost(for two people)",
        "votes"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ]),
                categorical_features
            ),
            (
                "num",
                SimpleImputer(strategy="median"),
                numerical_features
            )
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    col1.metric("Mean Absolute Error", round(mae, 3))
    col2.metric("R² Score", round(r2, 3))

    st.divider()

    st.subheader("Enter Restaurant Information")

    location = st.selectbox(
        "Restaurant Location",
        sorted(df["location"].dropna().unique())
    )

    cuisines = st.selectbox(
        "Cuisine Type",
        sorted(df["cuisines"].dropna().unique())
    )

    online_order = st.selectbox(
        "Online Order",
        sorted(df["online_order"].dropna().unique())
    )

    book_table = st.selectbox(
        "Table Booking",
        sorted(df["book_table"].dropna().unique())
    )

    cost = st.number_input(
        "Approximate Cost for Two People",
        min_value=0,
        value=500
    )

    votes = st.number_input(
        "Number of Votes",
        min_value=0,
        value=100
    )

    if st.button("Predict Restaurant Rating"):

        new_restaurant = pd.DataFrame([{
            "location": location,
            "cuisines": cuisines,
            "online_order": online_order,
            "book_table": book_table,
            "approx_cost(for two people)": cost,
            "votes": votes
        }])

        predicted_rating = model.predict(new_restaurant)[0]

        predicted_rating = np.clip(predicted_rating, 0, 5)

        st.success("Rating Prediction Completed!")

        st.markdown(
            f"## ⭐ Predicted Rating: {predicted_rating:.2f} / 5"
        )

        st.info(
            "This rating is an estimate generated by the trained "
            "Random Forest Regression model."
        )
