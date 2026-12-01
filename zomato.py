#!/usr/bin/env python
# coding: utf-8

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import os
# import seaborn as sns
# from sklearn.compose import ColumnTransformer
# from sklearn.preprocessing import OneHotEncoder
# from sklearn.pipeline import Pipeline
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import mean_absolute_error, r2_score
# from sklearn.impute import SimpleImputer

# In[ ]:





# In[3]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive.zip")
df.head(2)


# In[4]:


df.shape


# In[5]:


df.info()


# In[6]:


df.describe()


# In[7]:


df.isnull().sum()


# In[8]:


df.drop_duplicates(inplace=True)

df['rate'] = df['rate'].astype(str).str.replace('/5', '', regex=False)

df['rate'] = pd.to_numeric(df['rate'], errors='coerce')

df['approx_cost(for two people)'] = (
    df['approx_cost(for two people)']
    .astype(str)
    .str.replace(',', '', regex=False)
)

df['approx_cost(for two people)'] = pd.to_numeric(
    df['approx_cost(for two people)'], errors='coerce'
)

df.dropna(subset=['rate'], inplace=True)

print(df.isnull().sum())


# In[9]:


plt.figure(figsize=(10,5))
df['location'].value_counts().head(10).plot(kind='bar')
plt.title("Top 10 Restaurant Locations")
plt.xlabel("Location")
plt.ylabel("Number of Restaurants")
plt.show()


# In[10]:


plt.figure(figsize=(8,5))
sns.histplot(df['rate'], bins=20, kde=True)
plt.title("Restaurant Rating Distribution")
plt.show()


# In[11]:


sns.countplot(data=df, x='online_order')
plt.title("Online Order Availability")
plt.show()


# In[12]:


print("Dataset shape:", df.shape)

print("\nRating values:")
print(df['rate'].head(20))

print("\nMissing ratings:")
print(df['rate'].isnull().sum())

print("\nRating data type:")
print(df['rate'].dtype)


# In[13]:


features = [
    'online_order',
    'book_table',
    'votes',
    'location',
    'rest_type',
    'cuisines',
    'approx_cost(for two people)'
]

X = df[features]
y = df['rate']

# Remove rows where target value is missing
valid_rows = y.notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows]

# Separate categorical and numerical columns
categorical = X.select_dtypes(include='object').columns
numerical = X.select_dtypes(exclude='object').columns

# Preprocessing
preprocessor = ColumnTransformer([
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), categorical),

    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median'))
    ]), numerical)
])

# Create model
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))


# In[16]:


plt.figure(figsize=(8,5))

plt.scatter(y_test, predictions)

plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")

plt.title("Actual vs Predicted Restaurant Ratings")

plt.show()


# In[17]:


new_restaurant = pd.DataFrame([{
    'online_order': 'Yes',
    'book_table': 'Yes',
    'votes': 500,
    'location': 'BTM',
    'rest_type': 'Casual Dining',
    'cuisines': 'North Indian',
    'approx_cost(for two people)': 800
}])

result = model.predict(new_restaurant)

print("Predicted Restaurant Rating:", round(result[0], 2))


# 

# In[ ]:





# In[ ]:





# In[ ]:




