#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv('solarpowergeneration.csv')
df


# In[2]:


df.info() #number of non-null entries, data type of each column, and memory usage.


# In[3]:


df.isnull().sum() #Checking null values


# In[4]:


#as there is one null value in 'average-wind-speed-(period)' column, let's replace it with median
df.fillna(value=df['average-wind-speed-(period)'].median(),inplace=True)
df.isnull().sum()  #Verifying null values after replacing 


# In[5]:


df.describe() #Summary statistics


# In[6]:


#Histogram
plt.figure(figsize=(12, 6))
df.hist(figsize=(15,10))


# In[7]:


# Generate a pair plot
sns.pairplot(df)
plt.suptitle('Pair Plot of Solar Power Generation Data', y=1.02)
plt.show()


# In[8]:


#Boxplot

for column in df.columns:
  if column != 'sky-cover':
    plt.figure(figsize=(10, 10))
    sns.boxplot(df[column])
    plt.title(f"Box Plot of {column}")
    plt.show()


# In[9]:


#scatter plot (except sky View)
for col in ['distance-to-solar-noon','temperature', 'wind-direction', 'wind-speed',
             'visibility', 'humidity', 'average-wind-speed-(period)',
            'average-pressure-(period)']:
    plt.figure()
    plt.scatter(df[col], df['power-generated'])
    plt.xlabel(col)
    plt.ylabel('power-generated')
    plt.title(f'Scatter plot of {col} vs. power-generated')
    plt.show()

plt.figure()
plt.scatter(df.index, df['power-generated'])
plt.xlabel('Index')
plt.ylabel('power-generated')
plt.title('Scatter plot of Index vs. power-generated')
plt.show()


# In[10]:


#kDE plot (smoothie version of histogram)

plt.figure(figsize=(12,8))
#plot2
plt.subplot(2,2,1)
sns.kdeplot(df['distance-to-solar-noon'], color='green')
plt.title('distance-to-solar-noon')

#plot2
plt.subplot(2,2,2)
sns.kdeplot(df['temperature'], color='red')
plt.title('temperature')
#plot3
plt.subplot(2,2,3)
sns.kdeplot(df['wind-speed'], color='blue')
plt.title('wind-speed')
#plot4
plt.subplot(2,2,4)
sns.kdeplot(df['average-wind-speed-(period)'], color='yellow')
plt.title('average-wind-speed-(period)')
plt.figure(figsize=(12,8))
#plot5
plt.subplot(3,2,1)
sns.kdeplot(df['visibility'], color='orange')
plt.title('visibility')
#plot6
plt.subplot(3,2,2)
sns.kdeplot(df['humidity'], color='purple')
plt.title('humidity')
#plot7
plt.subplot(3,2,3)
sns.kdeplot(df['average-pressure-(period)'], color='pink')
plt.title('average-pressure-(period)')
#plot8
plt.subplot(3,2,4)
sns.kdeplot(df['wind-direction'], color='brown')
plt.title('wind-direction')
#plot9
plt.subplot(3,2,5)
sns.kdeplot(df['sky-cover'], color='black')
plt.title('sky-cover')
plt.show()
#plot10
plt.subplot(3,2,6)
sns.kdeplot(df['power-generated'], color='red')
plt.title('power-generated')
plt.tight_layout()
plt.show()


# In[11]:


# Bar graph for sky view

sky_cover_counts = df['sky-cover'].value_counts()

plt.figure(figsize=(8, 6))
sky_cover_counts.plot(kind='bar')
plt.xlabel('Sky Cover')
plt.ylabel('Count')
plt.title('Distribution of Sky Cover')
plt.xticks(rotation=0)
plt.show()


# In[12]:


# Compute the correlation matrix
corr_matrix = df.corr()

# Plot the heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap of Solar Power Generation Dataset')
plt.show()
corr_matrix


# In[13]:


#Scatterplot
plt.figure(figsize=(12, 8))
sns.scatterplot(df)


# In[14]:


# Columns to check for outliers
columns_to_check = ['wind-direction', 'wind-speed', 'visibility', 'humidity', 'average-wind-speed-(period)', 'average-pressure-(period)']

# Function to replace outliers with the median
def replace_outliers_with_median(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    median = df[column].median()

    # Replace outliers with the median
    df[column] = df[column].apply(lambda x: median if x < lower_bound or x > upper_bound else x)

# Apply the function to each specified column
for column in columns_to_check:
    replace_outliers_with_median(df, column)
df


# In[15]:


from scipy.stats import skew, kurtosis
for i in df.columns:
# Calculate skewness and kurtosis
    skewness = skew(df[i])
    kurt = kurtosis(df[i], fisher=True)  # fisher=True for excess kurtosis



# Plotting the distribution with skewness and kurtosis information
    plt.figure(figsize=(10, 6))
    plt.hist(df[i], bins=30, edgecolor='k', alpha=0.7)
    plt.axvline(df[i].mean(), color='red', linestyle='dashed', linewidth=1)
    plt.axvline(df[i].median(), color='blue', linestyle='dashed', linewidth=1)
    plt.title(f"Distribution of {i}\nSkewness: {skewness:.2f}, Kurtosis: {kurt:.2f}")
    plt.xlabel(i)
    plt.ylabel('Frequency')
    plt.show()
print(f"Skewness: {skewness}")
print(f"Kurtosis: {kurt}")


# In[16]:


X=df.iloc[:,:9]
Y=df['power-generated']


# In[17]:


# Standardize the data except distance-to-solar-noo,sky-cover ,and  target variable y power-generated save it df

from sklearn.preprocessing import StandardScaler

# Select columns to standardize (excluding 'distance-to-solar-noon', 'sky-cover', and 'power-generated')
columns_to_standardize = ['wind-direction','temperature', 'wind-speed', 'visibility', 'humidity',
                           'average-wind-speed-(period)', 'average-pressure-(period)']

# Create a StandardScaler object
scaler = StandardScaler()

# Fit the scaler to the selected columns and transform them
df[columns_to_standardize] = scaler.fit_transform(df[columns_to_standardize])

df


# In[18]:


from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=42)
# Print the shapes of the training and testing sets
print("X_train shape:", X_train.shape)
print("Y_train shape:", Y_train.shape)
print("X_test shape:", X_test.shape)
print("Y_test shape:", Y_test.shape)


# 

# In[19]:


from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

# Initialize and train the Linear Regression model
linear_model = LinearRegression()
linear_model.fit(X_train, Y_train)

# Predict on the training set and test set
Y_train_pred = linear_model.predict(X_train)
Y_test_pred = linear_model.predict(X_test)

# Calculate R² and RMSE for training set
r2_train = r2_score(Y_train, Y_train_pred)
rmse_train = np.sqrt(mean_squared_error(Y_train, Y_train_pred))

# Calculate R² and RMSE for test set
r2_test = r2_score(Y_test, Y_test_pred)
rmse_test = np.sqrt(mean_squared_error(Y_test, Y_test_pred))

# Print the results
print(f"Linear Regression Training R²: {r2_train}")
print(f"Linear Regression Training RMSE: {rmse_train}")
print(f"Linear Regression Test R²: {r2_test}")
print(f"Linear Regression Test RMSE: {rmse_test}")


# In[20]:


from sklearn.linear_model import Lasso

# Initialize and train the Lasso Regression model
lasso_model = Lasso(alpha=1)
lasso_model.fit(X_train, Y_train)

# Predict on the training set and test set
Y_train_pred = lasso_model.predict(X_train)
Y_test_pred = lasso_model.predict(X_test)

# Calculate R² and RMSE for training set
r2_train = r2_score(Y_train, Y_train_pred)
rmse_train = np.sqrt(mean_squared_error(Y_train, Y_train_pred))

# Calculate R² and RMSE for test set
r2_test = r2_score(Y_test, Y_test_pred)
rmse_test = np.sqrt(mean_squared_error(Y_test, Y_test_pred))

# Print the results
print(f"Lasso Regression Training R²: {r2_train}")
print(f"Lasso Regression Training RMSE: {rmse_train}")
print(f"Lasso Regression Test R²: {r2_test}")
print(f"Lasso Regression Test RMSE: {rmse_test}")


# In[21]:


from sklearn.linear_model import Ridge

# Initialize and train the Ridge Regression model
ridge_model = Ridge()
ridge_model.fit(X_train, Y_train)

# Predict on the training set and test set
Y_train_pred = ridge_model.predict(X_train)
Y_test_pred = ridge_model.predict(X_test)

# Calculate R² and RMSE for training set
r2_train = r2_score(Y_train, Y_train_pred)
rmse_train = np.sqrt(mean_squared_error(Y_train, Y_train_pred))

# Calculate R² and RMSE for test set
r2_test = r2_score(Y_test, Y_test_pred)
rmse_test = np.sqrt(mean_squared_error(Y_test, Y_test_pred))

# Print the results
print(f"Ridge Regression Training R²: {r2_train}")
print(f"Ridge Regression Training RMSE: {rmse_train}")
print(f"Ridge Regression Test R²: {r2_test}")
print(f"Ridge Regression Test RMSE: {rmse_test}")


# In[22]:


from sklearn.svm import SVR

# Initialize and train the SVR model with RBF kernel
svr_rbf_model = SVR(kernel='rbf',C=900)
svr_rbf_model.fit(X_train, Y_train)

# Predict on the training set and test set
Y_train_pred = svr_rbf_model.predict(X_train)
Y_test_pred = svr_rbf_model.predict(X_test)

# Calculate R² and RMSE for training set
r2_train = r2_score(Y_train, Y_train_pred)
rmse_train = np.sqrt(mean_squared_error(Y_train, Y_train_pred))

# Calculate R² and RMSE for test set
r2_test = r2_score(Y_test, Y_test_pred)
rmse_test = np.sqrt(mean_squared_error(Y_test, Y_test_pred))

# Print the results
print(f"SVR (RBF Kernel) Training R²: {r2_train}")
print(f"SVR (RBF Kernel) Training RMSE: {rmse_train}")
print(f"SVR (RBF Kernel) Test R²: {r2_test}")
print(f"SVR (RBF Kernel) Test RMSE: {rmse_test}")


# In[23]:


from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

# Initialize the Decision Tree model
dt_model = DecisionTreeRegressor(random_state=42)

# Define the parameter grid
param_grid_dt = {
    'max_depth': [None, 10, 20, 30, 40, 50],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': [8,9]
}

# Initialize Grid Search with cross-validation
grid_search_dt = GridSearchCV(estimator=dt_model, param_grid=param_grid_dt, cv=5, n_jobs=-1, scoring='r2')

# Fit Grid Search to the training data
grid_search_dt.fit(X_train, Y_train)

# Print the best parameters and the best score
print("Best parameters found for Decision Tree: ", grid_search_dt.best_params_)
print("Best R² score for Decision Tree: ", grid_search_dt.best_score_)

# Use the best estimator to make predictions
best_dt_model = grid_search_dt.best_estimator_

# Predict on the training set and test set
Y_train_pred_dt = best_dt_model.predict(X_train)
Y_test_pred_dt = best_dt_model.predict(X_test)

# Calculate R² and RMSE for training set
r2_train_dt = r2_score(Y_train, Y_train_pred_dt)
rmse_train_dt = np.sqrt(mean_squared_error(Y_train, Y_train_pred_dt))

# Calculate R² and RMSE for test set
r2_test_dt = r2_score(Y_test, Y_test_pred_dt)
rmse_test_dt = np.sqrt(mean_squared_error(Y_test, Y_test_pred_dt))

# Print the results
print(f"Decision Tree with Grid Search Training R²: {r2_train_dt}")
print(f"Decision Tree with Grid Search Training RMSE: {rmse_train_dt}")
print(f"Decision Tree with Grid Search Test R²: {r2_test_dt}")
print(f"Decision Tree with Grid Search Test RMSE: {rmse_test_dt}")


# In[24]:


from sklearn.ensemble import RandomForestRegressor

# Initialize the Random Forest model
rf_model = RandomForestRegressor(random_state=42)

# Define the parameter grid for Random Forest
param_grid_rf = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': [8,9]
}

# Initialize Grid Search with Random Forest
grid_search_rf = GridSearchCV(estimator=rf_model, param_grid=param_grid_rf, cv=5, n_jobs=-1, scoring='r2')

# Fit Grid Search to the training data
grid_search_rf.fit(X_train, Y_train)

# Print the best parameters and the best score
print("Best parameters found for Random Forest: ", grid_search_rf.best_params_)
print("Best R² score for Random Forest: ", grid_search_rf.best_score_)

# Use the best estimator to make predictions
best_rf_model = grid_search_rf.best_estimator_

# Predict on the training set and test set
Y_train_pred_rf = best_rf_model.predict(X_train)
Y_test_pred_rf = best_rf_model.predict(X_test)

# Calculate R² and RMSE for training set
r2_train_rf = r2_score(Y_train, Y_train_pred_rf)
rmse_train_rf = np.sqrt(mean_squared_error(Y_train, Y_train_pred_rf))

# Calculate R² and RMSE for test set
r2_test_rf = r2_score(Y_test, Y_test_pred_rf)
rmse_test_rf = np.sqrt(mean_squared_error(Y_test, Y_test_pred_rf))

# Print the results
print(f"Random Forest with Grid Search Training R²: {r2_train_rf}")
print(f"Random Forest with Grid Search Training RMSE: {rmse_train_rf}")
print(f"Random Forest with Grid Search Test R²: {r2_test_rf}")
print(f"Random Forest with Grid Search Test RMSE: {rmse_test_rf}")


# In[25]:


from sklearn.ensemble import AdaBoostRegressor

# Initialize the AdaBoost model
ada_model = AdaBoostRegressor(random_state=42)

# Define the parameter grid for AdaBoost
param_grid_ada = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.1, 1.0]
}

# Initialize Grid Search with cross-validation for AdaBoost
grid_search_ada = GridSearchCV(estimator=ada_model, param_grid=param_grid_ada, cv=5, n_jobs=-1, scoring='r2')

# Fit Grid Search to the training data
grid_search_ada.fit(X_train, Y_train)

# Print the best parameters and the best score
print("Best parameters found for AdaBoost: ", grid_search_ada.best_params_)
print("Best R² score for AdaBoost: ", grid_search_ada.best_score_)

# Use the best estimator to make predictions
best_ada_model = grid_search_ada.best_estimator_

# Predict on the training set and test set
Y_train_pred_ada = best_ada_model.predict(X_train)
Y_test_pred_ada = best_ada_model.predict(X_test)

# Calculate R² and RMSE for training set
r2_train_ada = r2_score(Y_train, Y_train_pred_ada)
rmse_train_ada = np.sqrt(mean_squared_error(Y_train, Y_train_pred_ada))

# Calculate R² and RMSE for test set
r2_test_ada = r2_score(Y_test, Y_test_pred_ada)
rmse_test_ada = np.sqrt(mean_squared_error(Y_test, Y_test_pred_ada))

# Print the results
print(f"AdaBoost with Grid Search Training R²: {r2_train_ada}")
print(f"AdaBoost with Grid Search Training RMSE: {rmse_train_ada}")
print(f"AdaBoost with Grid Search Test R²: {r2_test_ada}")
print(f"AdaBoost with Grid Search Test RMSE: {rmse_test_ada}")


# In[26]:


import xgboost as xgb

# Initialize the XGBoost model
xgb_model = xgb.XGBRegressor(random_state=42)

# Define the parameter grid for XGBoost
param_grid_xgb = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 6, 9],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 0.9],
    'gamma': [0, 0.1, 0.2]
}

# Initialize Grid Search with cross-validation for XGBoost
grid_search_xgb = GridSearchCV(estimator=xgb_model, param_grid=param_grid_xgb, cv=5, n_jobs=-1, scoring='r2')

# Fit Grid Search to the training data
grid_search_xgb.fit(X_train, Y_train)

# Print the best parameters and the best score
print("Best parameters found for XGBoost: ", grid_search_xgb.best_params_)
print("Best R² score for XGBoost: ", grid_search_xgb.best_score_)

# Use the best estimator to make predictions
best_xgb_model = grid_search_xgb.best_estimator_

# Predict on the training set and test set
Y_train_pred_xgb = best_xgb_model.predict(X_train)
Y_test_pred_xgb = best_xgb_model.predict(X_test)

# Calculate R² and RMSE for training set
r2_train_xgb = r2_score(Y_train, Y_train_pred_xgb)
rmse_train_xgb = np.sqrt(mean_squared_error(Y_train, Y_train_pred_xgb))

# Calculate R² and RMSE for test set
r2_test_xgb = r2_score(Y_test, Y_test_pred_xgb)
rmse_test_xgb = np.sqrt(mean_squared_error(Y_test, Y_test_pred_xgb))

# Print the results
print(f"XGBoost with Grid Search Training R²: {r2_train_xgb}")
print(f"AdaBoost with Grid Search Training RMSE: {rmse_train_ada}")
print(f"AdaBoost with Grid Search Test R²: {r2_test_ada}")
print(f"AdaBoost with Grid Search Test RMSE: {rmse_test_ada}")


# In[27]:


from xgboost import XGBRegressor

# Define the models
models = {
    'Linear Regression': LinearRegression(),
    'Lasso Regression': Lasso(alpha=0.1),
    'Ridge Regression': Ridge(alpha=1.0),
    'SVR (RBF Kernel)': SVR(kernel='rbf'),
    'Decision Tree': DecisionTreeRegressor(random_state=42,**grid_search_dt.best_params_),
    'Random Forest': RandomForestRegressor(random_state=42, **grid_search_rf.best_params_),
    'AdaBoost': AdaBoostRegressor(random_state=42, **grid_search_ada.best_params_),
    'XGBoost': XGBRegressor(random_state=42, **grid_search_xgb.best_params_)
}

# Function to calculate RMSE and R2
def evaluate_model(model, X_train, X_test, Y_train, Y_test):
    model.fit(X_train, Y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    rmse_train = np.sqrt(mean_squared_error(Y_train, y_train_pred))
    rmse_test = np.sqrt(mean_squared_error(Y_test, y_test_pred))
    r2_train = r2_score(Y_train, y_train_pred)
    r2_test = r2_score(Y_test, y_test_pred)
    return rmse_train, rmse_test, r2_train, r2_test

# Evaluate each model
results = {}
for name, model in models.items():
    rmse_train, rmse_test, r2_train, r2_test = evaluate_model(model, X_train, X_test, Y_train, Y_test)
    results[name] = {
        'RMSE Train': rmse_train,
        'RMSE Test': rmse_test,
        'R² Train': r2_train,
        'R² Test': r2_test
    }

# Create a DataFrame to display the results
results_df = pd.DataFrame(results).T
print(results_df)


# In[28]:


rmse_train=[]
rmse_test=[]
r2_train=[]
r2_test=[]

for i in range(1,100,1):
    X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.25,random_state=i)
    xgb_model = xgb.XGBRegressor(random_state=42, **grid_search_xgb.best_params_)
    xgb_model.fit(X_train,Y_train)
    ypred_train_xg=xgb_model.predict(X_train)
    ypred_tes_xg=xgb_model.predict(X_test)
    rmse_train.append(np.sqrt(mean_squared_error(Y_train, ypred_train_xg)))
    rmse_test.append(np.sqrt(mean_squared_error(Y_test, ypred_tes_xg)))
    r2_train.append(r2_score(Y_train, ypred_train_xg))
    r2_test.append(r2_score(Y_test, ypred_tes_xg))
    
print('XGBoost cross validation results')
print('Train RMSE:',np.mean(rmse_train))
print('Test RMSE:',np.mean(rmse_test))
print("Train R2:",np.mean(r2_train))
print("Test R2:",np.mean(r2_test))


# In[30]:


# Create scatter plots for actual vs predicted values
plt.figure(figsize=(12, 8))
plt.scatter(Y_train, ypred_train_xg, color='blue', alpha=0.6, label='Train Data')
plt.scatter(Y_test, ypred_tes_xg, color='green', alpha=0.6, label='Test Data')
plt.plot([Y.min(), Y.max()], [Y.min(), Y.max()], 'r--', lw=2)  # Diagonal line
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Actual vs. Predicted Values (XGBoost)')
plt.legend()
plt.show()


# In[ ]:




