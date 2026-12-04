#!/usr/bin/env python
# coding: utf-8

# ---
#  ## step1- Understand the problem
# ---
# |Question | Answer |
# |---|---|
# | Target | **Restaurant rating **- out of 5|
# | Task | **Regression** -the answer is a number|
# | Features | Location, cuisine, cost, votes, online order, table booking, restaurant type |
# | Measure | **MAE, RMSE and R² score**|
# | User | Restaurant owners, customers, food entrepreneurs and food analysts|

# ## step2- import libraries and load the data

# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


# In[4]:


sns.set_style("whitegrid")


# In[5]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive.zip")
print(df.shape)
df.head(2)


# ## step-3 explore the data
# 

# In[6]:


df.info()
print("\nMissing values:\n",df.isnull().sum())
print("\nDuplicate rows:",df.duplicated().sum())
df.describe()


# In[7]:


histogram = sns.histplot(
    df["rate"],
    bins=40,
    kde=True
)

plt.title("Distribution of Restaurant Ratings in Bangalore")
plt.xlabel("Restaurant Rating")
plt.ylabel("Number of Restaurants")
plt.xticks(rotation=90)
plt.show()


# In[8]:


import plotly.express as px

# Exclude NEW ratings (-1)
rating_df = df[df["rate"] != -1]

fig = px.histogram(
    rating_df,
    x="rate",
    nbins=9,
    title="Distribution of Restaurant Ratings in Bangalore",
    labels={
        "rate": "Restaurant Rating",
        "count": "Number of Restaurants"
    }
)

fig.update_layout(
    xaxis=dict(
        title="Restaurant Rating",
        tickmode="array",
        tickvals=[1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]
    ),
    yaxis_title="Number of Restaurants",
    bargap=0.1
)

fig.show()


# In[9]:


# Exclude NEW ratings (-1)
rating_df = df[df["rate"] != -1]

fig = px.strip(
    rating_df,
    x="online_order",
    y="rate",
    color="online_order",
    stripmode="overlay",
    title="Online Order vs Restaurant Rating",
    labels={
        "online_order": "Online Order",
        "rate": "Restaurant Rating"
    },
    hover_data=["name", "votes"]
)

fig.update_traces(
    jitter=0.3,
    marker=dict(opacity=0.5, size=5)
)

fig.update_layout(
    yaxis_title="Restaurant Rating",
    xaxis_title="Online Order"
)

fig.show()


# In[ ]:





# In[10]:


sns.scatterplot(data=df,x="approx_cost(for two people)",y="rate",hue="online_order",alpha=0.7)
plt.title("approx_cost(for two people) v/s rate, coloured by online_order")
plt.show()


# ## step 4 clean the data
# >#### 1. Clean restaurant rating
# >### "4.1/5" -> 4.1
# >#### 2. Clean restaurant cost
# >### "1,200" -> 1200
# >### 

# In[ ]:





# In[11]:


# Clean restaurant rating
df["rate"] = df["rate"].replace("NEW", "-1")

df["rate"] = (
    df["rate"]
    .astype(str)
    .str.replace("/5", "", regex=False)
)

df["rate"] = pd.to_numeric(df["rate"], errors="coerce")

# Clean restaurant cost
cost_col = "approx_cost(for two people)"

df[cost_col] = (
    df[cost_col]
    .astype(str)
    .str.replace(",", "", regex=False)
)

df[cost_col] = pd.to_numeric(
    df[cost_col], errors="coerce"
)


print(df[["rate", cost_col]].head(10))


# In[12]:


bins = [0.99, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5.1]

labels = ["1–1.5", "1.5–2", "2–2.5", "2.5–3",
          "3–3.5", "3.5–4", "4–4.5", "4.5–5"]

# Group ratings
df["rating_group"] = pd.cut(
    df["rate"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

# Count restaurants in each group
rating_counts = df["rating_group"].value_counts().sort_index()

# Plot
sns.barplot(
    x=rating_counts.index,
    y=rating_counts.values
)

plt.title("Number of Restaurants by Rating Group")
plt.xlabel("Restaurant Rating")
plt.ylabel("Number of Restaurants")
plt.xticks(rotation=45)

plt.show()


# In[13]:


df=df.drop_duplicates()
print(df.shape)


# ## step-5 turn the text columns into numbers(one-hot encoding)

# In[14]:


from sklearn.preprocessing import OneHotEncoder

# Select text columns
text_columns = [
    "online_order",
    "book_table",
    "location",
    "rest_type",
    "cuisines",
    "listed_in(type)",
    "listed_in(city)"
]

# Create encoder
encoder = OneHotEncoder(handle_unknown="ignore")

# Convert text columns
encoded_data = encoder.fit_transform(df[text_columns])

# Convert into DataFrame
encoded_df = pd.DataFrame(
    encoded_data.toarray(),
    columns=encoder.get_feature_names_out(text_columns),
    index=df.index
)

# Display converted data
print(encoded_df.head())


# In[15]:


print("Original values:")
print(df["online_order"].head(10))

print("\nConverted columns:")
print(encoded_df.filter(like="online_order").head(10))


# ## step6 split into training amd testing data

# In[16]:


# Input features
X = df.drop("rate", axis=1)

# Target variable
y = df["rate"]
df_model = df[df["rate"] != -1].copy()

X = df_model.drop("rate", axis=1)
y = df_model["rate"]


# In[17]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
print("Original dataset:", X.shape)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# In[18]:


from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import numpy as np
import pandas as pd


# In[19]:


models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}


# In[20]:


print("Missing ratings:", df["rate"].isnull().sum())

print("NEW ratings:", (df["rate"] == -1).sum())


# In[21]:


# Convert ratings into numeric values
df["rate"] = df["rate"].astype(str).str.replace("/5", "", regex=False)

df["rate"] = df["rate"].replace("NEW", "-1")

df["rate"] = pd.to_numeric(df["rate"], errors="coerce")

# Remove missing and NEW ratings
df_model = df[
    (df["rate"].notna()) &
    (df["rate"] != -1)
].copy()


# In[22]:


X = df_model.drop("rate", axis=1)

y = df_model["rate"]


# In[23]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# In[24]:


print("Missing values in y_train:", y_train.isnull().sum())
print("Missing values in y_test:", y_test.isnull().sum())

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# In[25]:


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Identify numerical and categorical columns
numerical_features = X_train.select_dtypes(
    include=['int64', 'float64']
).columns

categorical_features = X_train.select_dtypes(
    include=['object', 'category']
).columns

# Numerical preprocessing
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ('num', numerical_transformer, numerical_features),
    ('cat', categorical_transformer, categorical_features)
])


# In[26]:


trained_models = {}

for name, regressor in models.items():

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])

    # Train model
    model.fit(X_train, y_train)

    # Store trained model
    trained_models[name] = model

    print(name, "training completed!")


# In[ ]:


predictions = {}

for name, model in trained_models.items():

    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    print(name)
    print("Actual ratings:    ", y_test.head().values)
    print("Predicted ratings: ", y_pred[:5])
    print("-" * 50)


# In[ ]:


results = []

for name, y_pred in predictions.items():

    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

results_df = pd.DataFrame(results)

display(results_df)


# In[ ]:


import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

results = []

for name, model in trained_models.items():

    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

results = pd.DataFrame(results)

# Sort by lowest MAE
results = results.sort_values(by="MAE").reset_index(drop=True)

display(results)


# In[ ]:


best_name = results.iloc[0]["Model"]

best_model = trained_models[best_name]

print("Best Model:", best_name)


# In[ ]:


import matplotlib.pyplot as plt

pred = best_model.predict(X_test)

plt.figure(figsize=(6, 6))

plt.scatter(y_test, pred, alpha=0.5)

lims = [1, 5]

plt.plot(lims, lims, "r--", label="Perfect Prediction")

plt.xlim(lims)
plt.ylim(lims)

plt.xlabel("Actual Restaurant Rating")
plt.ylabel("Predicted Restaurant Rating")

plt.title(f"Actual vs Predicted - {best_name}")

plt.legend()
plt.show()


# In[ ]:


plt.figure(figsize=(8, 5))

plt.bar(results["Model"], results["MAE"])

plt.title("Comparison of Regression Models")
plt.xlabel("Regression Models")
plt.ylabel("Mean Absolute Error (MAE)")

plt.xticks(rotation=15)
plt.show()


# ## step 9 Predict a new person and save

# In[ ]:


new_restaurant = pd.DataFrame({
    "online_order": ["Yes"],
    "book_table": ["No"],
    "votes": [250],
    "location": ["Indiranagar"],
    "rest_type": ["Casual Dining"],
    "cuisines": ["North Indian, Chinese"],
    "approx_cost(for two people)": [800],
    "listed_in(type)": ["Delivery"],
    "listed_in(city)": ["Indiranagar"],
    
    
})
new_restaurant = new_restaurant.reindex(
    columns=X_train.columns
)

predicted_rating = best_model.predict(new_restaurant)
print(
    "Predicted Restaurant Rating:",
    round(predicted_rating[0], 2),
    "/ 5"
)



# In[ ]:


new_restaurant["Predicted_Rating"] = predicted_rating.round(2)

new_restaurant.to_csv(
    "new_restaurant_prediction.csv",
    index=False
)

print("Prediction saved successfully!")


# In[ ]:


display(new_restaurant)


# In[ ]:


import joblib
joblib.dump(best_model,r"D:\zomato--banglore-restauarant--analysis\zomato_predict.pk1")
print("Saved zomato predict")


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




