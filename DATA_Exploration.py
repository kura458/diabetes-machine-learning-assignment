#!/usr/bin/env python
# coding: utf-8

# In[5]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from urllib.request import urlretrieve

url = "https://hbiostat.org/data/repo/diabetes.csv"
file_path = "diabetes.csv"

urlretrieve(url, file_path)

print("Dataset downloaded successfully!")


# In[6]:


df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# In[7]:


df.head()


# In[8]:


# Display all column names
print("Column names:")
print(df.columns.tolist())

# Inspect data types and non-missing counts
df.info()


# In[9]:


# Count missing values in each column
print("Missing values per column:")
print(df.isnull().sum())

# Show only columns that have missing values
print("\nColumns with missing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])


# In[10]:


df.describe()


# In[11]:


print("GlyHb summary:")
print(df["glyhb"].describe())

print("\nMissing GlyHb values:",
      df["glyhb"].isnull().sum())


# In[12]:


# Calculate missing values and percentages
missing_summary = pd.DataFrame({
    "Missing Values": df.isnull().sum(),
    "Missing Percentage": (df.isnull().mean() * 100).round(2),
    "Available Values": df.notnull().sum()
})

# Display only columns with missing values
missing_summary = missing_summary[
    missing_summary["Missing Values"] > 0
]

missing_summary.sort_values(
    by="Missing Percentage",
    ascending=False
)


# In[13]:


plt.figure(figsize=(12, 5))

plt.bar(
    df.columns,
    df.isnull().sum()
)

plt.title("Missing Values per Column")
plt.xlabel("Columns")
plt.ylabel("Number of Missing Values")
plt.xticks(rotation=75)
plt.tight_layout()
plt.show()



# In[14]:


# Count missing values in the second blood-pressure readings
print("Both missing:",
      (df["bp.2s"].isna() & df["bp.2d"].isna()).sum())

print("Systolic missing, diastolic available:",
      (df["bp.2s"].isna() & df["bp.2d"].notna()).sum())

print("Diastolic missing, systolic available:",
      (df["bp.2d"].isna() & df["bp.2s"].notna()).sum())

print("Both available:",
      (df["bp.2s"].notna() & df["bp.2d"].notna()).sum())



# In[15]:


plt.figure(figsize=(8, 5))

plt.hist(
    df["glyhb"].dropna(),
    bins=20,
    edgecolor="black"
)

plt.title("Distribution of GlyHb")
plt.xlabel("GlyHb")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()


# In[16]:


# Identify categorical columns
categorical_cols = df.select_dtypes(
    include=["object", "category", "string"]
).columns

print("Categorical columns:")
print(categorical_cols.tolist())

# Show the distinct values in each categorical column
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False))


# In[17]:


plt.figure(figsize=(8, 5))

plt.hist(
    df["glyhb"].dropna(),
    bins=20,
    edgecolor="black"
)

plt.title("Distribution of GlyHb")
plt.xlabel("GlyHb")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()


# In[18]:


# Count duplicate rows
print("Duplicate rows:", df.duplicated().sum())

# Check whether record IDs are duplicated
print("Duplicate IDs:", df["id"].duplicated().sum())


# In[19]:


# Create a copy of the original dataset
df_clean = df.copy()

# Temporarily exclude columns with excessive missing values
df_clean = df_clean.drop(columns=["bp.2s", "bp.2d"])

# Fill missing numerical input values with their medians
numerical_cols = [
    "chol", "stab.glu", "hdl", "ratio",
    "age", "height", "weight", "bp.1s",
    "bp.1d", "waist", "hip", "time.ppn"
]

for col in numerical_cols:
    df_clean[col] = df_clean[col].fillna(
        df_clean[col].median()
    )

# Fill missing categorical values with the mode
df_clean["frame"] = df_clean["frame"].fillna(
    df_clean["frame"].mode()[0]
)

# Keep missing GlyHb values missing for now
print("Dataset shape:", df_clean.shape)
print("\nMissing values after preprocessing:")
print(df_clean.isnull().sum()[df_clean.isnull().sum() > 0])


# In[20]:


# Keep only records with known GlyHb targets
df_model = df_clean.dropna(subset=["glyhb"]).copy()

# Separate input features and target
X = df_model.drop(
    columns=["glyhb", "id"],
    errors="ignore"
)

y = df_model["glyhb"]

print("Feature shape:", X.shape)
print("Target shape:", y.shape)
print("\nRemaining missing feature values:", X.isnull().sum().sum())

display(X.head())
display(y.head())


# In[21]:


from sklearn.model_selection import train_test_split

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Display the shapes
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# In[22]:


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# Select numerical and categorical columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

# Create preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Fit preprocessing on training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data without refitting
X_test_processed = preprocessor.transform(X_test)

# Display results
print("Numerical features:", numerical_features)
print("Categorical features:", categorical_features)
print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)


# In[23]:


from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Create and train the model
model_lr = LinearRegression()
model_lr.fit(X_train_processed, y_train)

# Predict GlyHb values for test data
y_pred_lr = model_lr.predict(X_test_processed)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred_lr)
mse = mean_squared_error(y_test, y_pred_lr)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred_lr)

# Display results
print("Linear Regression Results")
print("--------------------------")
print(f"MAE:  {mae:.4f}")
print(f"MSE:  {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R² Score: {r2:.4f}")


# In[24]:


from sklearn.linear_model import Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone
import numpy as np
import pandas as pd

# Define the 10 additional regression models
models = {
    "Ridge Regression": Ridge(),
    "Lasso Regression": Lasso(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "AdaBoost": AdaBoostRegressor(random_state=42),
    "SVR": SVR(),
    "KNN": KNeighborsRegressor(),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42)
}

results = [{
    "Model": "Linear Regression",
    "MAE": mean_absolute_error(y_test, y_pred_lr),
    "MSE": mean_squared_error(y_test, y_pred_lr),
    "RMSE": np.sqrt(mean_squared_error(y_test, y_pred_lr)),
    "R2": r2_score(y_test, y_pred_lr)
}]

# Train and evaluate each additional model
for name, model in models.items():
    model.fit(X_train_processed, y_train)
    predictions = model.predict(X_test_processed)

    mse = mean_squared_error(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_test, predictions)
    })

# Display all 11 models, best R2 first
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="R2", ascending=False
).reset_index(drop=True)

display(results_df.round(4))


# In[1]:


# Step 1.3: Inspect dataset structure
df.info()


# In[2]:


# Statistical summary of numerical columns
df.describe()


# In[3]:


# Count missing values in each column
missing_values = df.isnull().sum()

print("Missing values per column:")
print(missing_values)

print("\nTotal missing values:", missing_values.sum())


# In[4]:


# Check duplicate records
print("Number of duplicate rows:", df.duplicated().sum())


# In[5]:


# Restore libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the previously downloaded dataset
file_path = "diabetes.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

display(df.head())


# In[6]:


df.info()


# In[7]:


df.describe()


# In[8]:


missing_values = df.isnull().sum()

print("Missing values per column:")
print(missing_values)

print("\nTotal missing values:", missing_values.sum())


# In[9]:


print("Number of duplicate rows:", df.duplicated().sum())


# In[10]:


# Create a separate working copy
df_clean = df.copy()

# Remove rows where the regression target is missing
df_clean = df_clean.dropna(subset=["glyhb"])

# Remove columns with more than 50% missing values
df_clean = df_clean.drop(columns=["bp.2s", "bp.2d"])

# Remove the identifier column
df_clean = df_clean.drop(columns=["id"])

print("Dataset after initial cleaning:")
print("Shape:", df_clean.shape)

print("\nRemaining missing values:")
print(df_clean.isnull().sum())

print("\nTotal remaining missing values:",
      df_clean.isnull().sum().sum())


# In[11]:


# Separate independent variables (X) and dependent variable (y)

X = df_clean.drop(columns=["glyhb"])
y = df_clean["glyhb"]

# Display dimensions
print("Features (X) shape:", X.shape)
print("Target (y) shape:", y.shape)

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget variable:")
print(y.name)


# In[12]:


# Display the first five feature records
display(X.head())

# Display the first five target values
display(y.head())


# In[14]:


from sklearn.model_selection import train_test_split

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Display the dimensions
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# In[15]:


# Identify numerical and categorical columns

numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("Numerical features:")
print(numerical_features)

print("\nCategorical features:")
print(categorical_features)

print("\nNumber of numerical features:", len(numerical_features))
print("Number of categorical features:", len(categorical_features))


# In[16]:


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Numerical preprocessing
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing pipelines
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

print("Preprocessing pipeline created successfully!")


# In[17]:


# Fit transformations using training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the learned transformations to testing data
X_test_processed = preprocessor.transform(X_test)

print("Training data after preprocessing:",
      X_train_processed.shape)

print("Testing data after preprocessing:",
      X_test_processed.shape)

print("\nRemaining missing values in training data:",
      np.isnan(X_train_processed).sum())

print("Remaining missing values in testing data:",
      np.isnan(X_test_processed).sum())


# In[1]:


# Import regression algorithms

from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    AdaBoostRegressor,
    GradientBoostingRegressor
)
from sklearn.svm import SVR

from xgboost import XGBRegressor
from catboost import CatBoostRegressor

# Define the regression models
models = {
    "Linear Regression": LinearRegression(),

    "Lasso": Lasso(),

    "Ridge": Ridge(),

    "ElasticNet": ElasticNet(),

    "KNN": KNeighborsRegressor(),

    "Decision Tree": DecisionTreeRegressor(random_state=42),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=100,
        random_state=42,
        verbosity=0
    ),

    "CatBoost": CatBoostRegressor(
        iterations=100,
        verbose=0,
        random_seed=42,
        thread_count=2
    ),

    "AdaBoost": AdaBoostRegressor(random_state=42),

    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    ),

    "Support Vector Regression": SVR()
}

print("Total regression models:", len(models))

for model_name in models:
    print("-", model_name)


# In[2]:


from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

import pandas as pd
import numpy as np

# Store model evaluation results
results = []

# Train and evaluate each model
for model_name, model in models.items():

    print("Training:", model_name)

    # Train the model
    model.fit(X_train_processed, y_train)

    # Make predictions
    y_pred = model.predict(X_test_processed)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    r2 = r2_score(y_test, y_pred)

    # Save results
    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

# Create comparison table
results_df = pd.DataFrame(results)

# Sort by RMSE (lowest error first)
results_df = results_df.sort_values(by="RMSE")

print("\nREGRESSION MODEL PERFORMANCE")
display(results_df.round(4))


# In[3]:


import pandas as pd
import numpy as np

# Load the original dataset
df = pd.read_csv("diabetes.csv")

# Repeat the initial cleaning
df_clean = df.copy()
df_clean = df_clean.dropna(subset=["glyhb"])
df_clean = df_clean.drop(columns=["bp.2s", "bp.2d", "id"])

# Separate features and target
X = df_clean.drop(columns=["glyhb"])
y = df_clean["glyhb"]

print("Dataset restored:", X.shape, y.shape)


# In[4]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

print("Training:", X_train.shape)
print("Testing:", X_test.shape)


# In[5]:


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Identify feature types
numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# Numerical pipeline
numerical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical pipeline
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combined preprocessing
preprocessor = ColumnTransformer([
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

# Process training and testing data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Training processed:", X_train_processed.shape)
print("Testing processed:", X_test_processed.shape)


# In[6]:


from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    AdaBoostRegressor,
    GradientBoostingRegressor
)
from sklearn.svm import SVR

from xgboost import XGBRegressor
from catboost import CatBoostRegressor

# Define all 12 regression models
models = {
    "Linear Regression": LinearRegression(),
    "Lasso": Lasso(),
    "Ridge": Ridge(),
    "ElasticNet": ElasticNet(),
    "KNN": KNeighborsRegressor(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42
    ),
    "XGBoost": XGBRegressor(
        n_estimators=100, random_state=42, verbosity=0
    ),
    "CatBoost": CatBoostRegressor(
        iterations=100, verbose=0,
        random_seed=42, thread_count=2
    ),
    "AdaBoost": AdaBoostRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "Support Vector Regression": SVR()
}

print("Total regression models:", len(models))


# In[7]:


from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Store evaluation results
results = []

# Train and evaluate every model
for model_name, model in models.items():

    print("Training:", model_name)

    # Train
    model.fit(X_train_processed, y_train)

    # Predict
    y_pred = model.predict(X_test_processed)

    # Evaluate
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

# Create results table
results_df = pd.DataFrame(results)

# Sort by lowest RMSE
results_df = results_df.sort_values(by="RMSE").reset_index(drop=True)

print("\nREGRESSION MODEL PERFORMANCE")
display(results_df.round(4))


# In[8]:


from sklearn.inspection import permutation_importance

# Calculate permutation importance on test data
importance = permutation_importance(
    models["Random Forest"],
    X_test_processed,
    y_test,
    n_repeats=20,
    random_state=42,
    scoring="neg_root_mean_squared_error"
)

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Create feature importance table
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance.importances_mean,
    "Std": importance.importances_std
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("TOP 10 IMPORTANT FEATURES FOR GlyHb PREDICTION")
display(importance_df.head(10).round(4))


# In[9]:


import matplotlib.pyplot as plt

# Select the top 10 features
top_features = importance_df.head(10).sort_values(
    by="Importance"
)

# Create horizontal bar chart
plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Permutation Importance")
plt.ylabel("Features")
plt.title("Top 10 Features for GlyHb Prediction")
plt.tight_layout()
plt.show()


# In[10]:


# Create diabetes classification labels
# 0 = Non-diabetic
# 1 = Diabetic

y_class = (df_clean["glyhb"] > 7.0).astype(int)

# Use the existing features without glyhb
X_class = df_clean.drop(columns=["glyhb"])

# Display class distribution
print("Diabetes classification distribution:")
print(y_class.value_counts().sort_index())

print("\nClass percentages:")
print((y_class.value_counts(normalize=True).sort_index() * 100).round(2))

print("\nClassification dataset shape:")
print("Features:", X_class.shape)
print("Target:", y_class.shape)


# In[11]:


from sklearn.model_selection import train_test_split

# Split classification dataset
X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(
    X_class,
    y_class,
    test_size=0.20,
    random_state=42,
    stratify=y_class
)

# Display dimensions
print("Training features:", X_train_class.shape)
print("Testing features:", X_test_class.shape)

print("\nTraining class distribution:")
print(y_train_class.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test_class.value_counts().sort_index())


# In[12]:


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Identify numerical and categorical features
numerical_features_class = X_train_class.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features_class = X_train_class.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# Numerical preprocessing
numerical_transformer_class = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer_class = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor_class = ColumnTransformer(transformers=[
    ("num", numerical_transformer_class, numerical_features_class),
    ("cat", categorical_transformer_class, categorical_features_class)
])

# Fit on training data and transform both datasets
X_train_class_processed = preprocessor_class.fit_transform(X_train_class)

X_test_class_processed = preprocessor_class.transform(X_test_class)

# Display results
print("Training data after preprocessing:",
      X_train_class_processed.shape)

print("Testing data after preprocessing:",
      X_test_class_processed.shape)

print("\nMissing values in training:",
      np.isnan(X_train_class_processed).sum())

print("Missing values in testing:",
      np.isnan(X_test_class_processed).sum())


# In[13]:


from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier
)
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

# Define classification models
class_models = {

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    ),

    "SVM": SVC(
        class_weight="balanced",
        probability=True,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    ),

    "AdaBoost": AdaBoostClassifier(
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        scale_pos_weight=5.5,
        eval_metric="logloss",
        random_state=42,
        verbosity=0
    ),

    "CatBoost": CatBoostClassifier(
        iterations=100,
        auto_class_weights="Balanced",
        verbose=0,
        random_seed=42,
        thread_count=2
    ),

    "Gaussian Naive Bayes": GaussianNB()
}

print("Total classification models:", len(class_models))

for model_name in class_models:
    print("-", model_name)


# In[14]:


import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Store model evaluation results
classification_results = []

# Train and evaluate every model
for name, model in class_models.items():

    # Train model
    model.fit(
        X_train_class_processed,
        y_train_class
    )

    # Predict test labels
    y_pred = model.predict(X_test_class_processed)

    # Predict probabilities for ROC-AUC
    y_prob = model.predict_proba(X_test_class_processed)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test_class, y_pred)
    precision = precision_score(y_test_class, y_pred, zero_division=0)
    recall = recall_score(y_test_class, y_pred, zero_division=0)
    f1 = f1_score(y_test_class, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test_class, y_prob)

    classification_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc
    })

# Create comparison table
classification_results_df = pd.DataFrame(classification_results)

# Sort by F1-score
classification_results_df = classification_results_df.sort_values(
    by="F1-Score",
    ascending=False
).reset_index(drop=True)

# Display results
print("CLASSIFICATION MODEL COMPARISON")
display(classification_results_df.round(4))


# In[15]:


from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Select the trained CatBoost model
best_class_model = class_models["CatBoost"]

# Generate predictions
y_pred_catboost = best_class_model.predict(X_test_class_processed)

# Confusion matrix
cm = confusion_matrix(
    y_test_class,
    y_pred_catboost,
    labels=[0, 1]
)

print("CATBOOST CONFUSION MATRIX")
print(cm)

# Detailed classification report
print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test_class,
    y_pred_catboost,
    labels=[0, 1],
    target_names=["Non-Diabetic", "Diabetic"],
    zero_division=0
))

# Visualize confusion matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Non-Diabetic", "Diabetic"],
    yticklabels=["Non-Diabetic", "Diabetic"]
)

plt.title("CatBoost - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()


# In[16]:


from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

# Select the trained CatBoost model
best_class_model = class_models["CatBoost"]

# Generate predictions
y_pred_catboost = best_class_model.predict(X_test_class_processed)

# Confusion matrix
cm = confusion_matrix(
    y_test_class,
    y_pred_catboost,
    labels=[0, 1]
)

print("CATBOOST CONFUSION MATRIX")
print(cm)

# Classification report
print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test_class,
    y_pred_catboost,
    labels=[0, 1],
    target_names=["Non-Diabetic", "Diabetic"],
    zero_division=0
))

# Plot confusion matrix using Matplotlib only
plt.figure(figsize=(7, 5))

plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("CatBoost - Confusion Matrix")
plt.colorbar()

plt.xticks([0, 1], ["Non-Diabetic", "Diabetic"])
plt.yticks([0, 1], ["Non-Diabetic", "Diabetic"])

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

# Display values inside the matrix
for i in range(2):
    for j in range(2):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center",
            color="black",
            fontsize=14
        )

plt.tight_layout()
plt.show()


# In[17]:


from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from catboost import CatBoostClassifier
import pandas as pd
import matplotlib.pyplot as plt

# Create a complete CatBoost pipeline
best_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor_class),
    ("classifier", CatBoostClassifier(
        iterations=100,
        auto_class_weights="Balanced",
        verbose=0,
        random_seed=42,
        thread_count=2
    ))
])

# Train using original training features
best_pipeline.fit(X_train_class, y_train_class)

# Calculate permutation importance
importance_result = permutation_importance(
    best_pipeline,
    X_test_class,
    y_test_class,
    scoring="roc_auc",
    n_repeats=20,
    random_state=42,
    n_jobs=1
)

# Create importance table
feature_importance_class = pd.DataFrame({
    "Feature": X_class.columns,
    "Importance": importance_result.importances_mean,
    "Std": importance_result.importances_std
})

# Sort from most to least important
feature_importance_class = feature_importance_class.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("DIABETES CLASSIFICATION - FEATURE IMPORTANCE")
display(feature_importance_class.round(4))

# Plot the top 10 features
top_features = feature_importance_class.head(10).sort_values(
    by="Importance"
)

plt.figure(figsize=(9, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 10 Features Associated with Diabetes Prediction")
plt.xlabel("Permutation Importance (ROC-AUC decrease)")
plt.ylabel("Features")
plt.tight_layout()
plt.show()


# In[18]:


import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_validate
)

from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostClassifier

# ==========================================
# Q1: RANDOM FOREST REGRESSION
# ==========================================

regression_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

regression_cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

regression_scores = cross_validate(
    regression_pipeline,
    X_train,
    y_train,
    cv=regression_cv,
    scoring={
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    },
    n_jobs=1
)

# ==========================================
# Q2: CATBOOST CLASSIFICATION
# ==========================================

classification_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor_class),
    ("model", CatBoostClassifier(
        iterations=100,
        auto_class_weights="Balanced",
        verbose=0,
        random_seed=42,
        thread_count=2
    ))
])

classification_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

classification_scores = cross_validate(
    classification_pipeline,
    X_train_class,
    y_train_class,
    cv=classification_cv,
    scoring={
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1": "f1",
        "ROC_AUC": "roc_auc"
    },
    n_jobs=1
)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("Q1: RANDOM FOREST - 5-FOLD CROSS-VALIDATION")

for metric in ["MAE", "RMSE"]:
    values = -regression_scores[f"test_{metric}"]
    print(
        f"{metric}: {values.mean():.4f} "
        f"+/- {values.std():.4f}"
    )

values = regression_scores["test_R2"]
print(f"R2: {values.mean():.4f} +/- {values.std():.4f}")

print("\nQ2: CATBOOST - 5-FOLD CROSS-VALIDATION")

for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
    values = classification_scores[f"test_{metric}"]
    print(
        f"{metric}: {values.mean():.4f} "
        f"+/- {values.std():.4f}"
    )


# In[19]:


from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor

# Random Forest pipeline
rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(random_state=42))
])

# Parameters to investigate
rf_parameters = {
    "model__n_estimators": [100, 200, 300, 400],
    "model__max_depth": [None, 5, 10, 15, 20],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": [1.0, "sqrt", "log2"]
}

# Randomized search with 5-fold cross-validation
rf_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=rf_parameters,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=regression_cv,
    random_state=42,
    n_jobs=1,
    verbose=1
)

# Fit using training data only
rf_search.fit(X_train, y_train)

print("\nRANDOM FOREST - BEST PARAMETERS")
print(rf_search.best_params_)

print("\nBEST CROSS-VALIDATION RMSE")
print(-rf_search.best_score_)


# In[21]:


from catboost import CatBoostClassifier
from sklearn.model_selection import RandomizedSearchCV

# CatBoost pipeline
catboost_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor_class),
    ("model", CatBoostClassifier(
        auto_class_weights="Balanced",
        verbose=0,
        random_seed=42,
        thread_count=2
    ))
])

# Parameters to investigate
catboost_parameters = {
    "model__iterations": [100, 200, 300],
    "model__depth": [4, 5, 6, 7],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__l2_leaf_reg": [3, 5, 7, 9]
}

# Randomized search with stratified 5-fold cross-validation
catboost_search = RandomizedSearchCV(
    estimator=catboost_pipeline,
    param_distributions=catboost_parameters,
    n_iter=15,
    scoring="f1",
    cv=classification_cv,
    random_state=42,
    n_jobs=1,
    verbose=1
)

# Fit using training data only
catboost_search.fit(X_train_class, y_train_class)

print("\nCATBOOST - BEST PARAMETERS")
print(catboost_search.best_params_)

print("\nBEST CROSS-VALIDATION F1-SCORE")
print(catboost_search.best_score_)


# In[22]:


import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ==========================================
# Q1: TUNED RANDOM FOREST REGRESSION
# ==========================================

best_rf_model = rf_search.best_estimator_

rf_predictions = best_rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_rmse = root_mean_squared_error(y_test, rf_predictions)
rf_r2 = r2_score(y_test, rf_predictions)

print("TUNED RANDOM FOREST REGRESSION")
print("MAE:", round(rf_mae, 4))
print("RMSE:", round(rf_rmse, 4))
print("R2:", round(rf_r2, 4))


# ==========================================
# Q2: TUNED CATBOOST CLASSIFICATION
# ==========================================

best_catboost_model = catboost_search.best_estimator_

catboost_predictions = best_catboost_model.predict(X_test_class)
catboost_probabilities = best_catboost_model.predict_proba(
    X_test_class
)[:, 1]

cat_accuracy = accuracy_score(
    y_test_class, catboost_predictions
)

cat_precision = precision_score(
    y_test_class, catboost_predictions, zero_division=0
)

cat_recall = recall_score(
    y_test_class, catboost_predictions, zero_division=0
)

cat_f1 = f1_score(
    y_test_class, catboost_predictions, zero_division=0
)

cat_auc = roc_auc_score(
    y_test_class, catboost_probabilities
)

print("\nTUNED CATBOOST CLASSIFICATION")
print("Accuracy:", round(cat_accuracy, 4))
print("Precision:", round(cat_precision, 4))
print("Recall:", round(cat_recall, 4))
print("F1-score:", round(cat_f1, 4))
print("ROC-AUC:", round(cat_auc, 4))


# ==========================================
# FINAL COMPARISON TABLE
# ==========================================

final_comparison = pd.DataFrame([
    {
        "Task": "Q1 Regression",
        "Version": "Original Random Forest",
        "MAE": 1.0086,
        "RMSE": 1.7615,
        "R2": 0.5347
    },
    {
        "Task": "Q1 Regression",
        "Version": "Tuned Random Forest",
        "MAE": rf_mae,
        "RMSE": rf_rmse,
        "R2": rf_r2
    },
    {
        "Task": "Q2 Classification",
        "Version": "Original CatBoost",
        "Accuracy": 0.8974,
        "Precision": 0.6111,
        "Recall": 0.9167,
        "F1-score": 0.7333,
        "ROC-AUC": 0.9444
    },
    {
        "Task": "Q2 Classification",
        "Version": "Tuned CatBoost",
        "Accuracy": cat_accuracy,
        "Precision": cat_precision,
        "Recall": cat_recall,
        "F1-score": cat_f1,
        "ROC-AUC": cat_auc
    }
])

print("\nFINAL ORIGINAL VS TUNED MODEL COMPARISON")
display(final_comparison.round(4))


# In[23]:


import matplotlib.pyplot as plt

# Get the top 10 regression features
top_regression = regression_importance.head(10).sort_values(
    by="Importance",
    ascending=True
)

# Create graph
plt.figure(figsize=(10, 6))

plt.barh(
    top_regression["Feature"],
    top_regression["Importance"]
)

plt.title(
    "Top 10 Feature Importance - GlyHb Regression",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Permutation Importance (Decrease in RMSE)")
plt.ylabel("Features")

plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()

# Save graph
plt.savefig(
    "Q1_Regression_Feature_Importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# In[24]:


import pandas as pd
import matplotlib.pyplot as plt

# Recreate the actual regression feature importance results
regression_importance_df = pd.DataFrame({
    "Feature": [
        "stab.glu",
        "chol",
        "height",
        "age",
        "time.ppn",
        "weight",
        "bp.1d",
        "ratio",
        "gender_female",
        "gender_male"
    ],
    "Importance": [
        1.2791,
        0.0216,
        0.0148,
        0.0097,
        0.0067,
        0.0055,
        0.0028,
        0.0018,
        0.0013,
        0.0007
    ]
})

# Sort features for horizontal bar chart
top_regression = regression_importance_df.sort_values(
    by="Importance",
    ascending=True
)

# Create graph
plt.figure(figsize=(10, 6))

plt.barh(
    top_regression["Feature"],
    top_regression["Importance"]
)

plt.title(
    "Top 10 Feature Importance - GlyHb Regression",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Permutation Importance (Decrease in RMSE)")
plt.ylabel("Features")

plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()

# Save graph
plt.savefig(
    "Q1_Regression_Feature_Importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Graph saved successfully!")


# In[25]:


import matplotlib.pyplot as plt

# Select the top 10 classification features
top_classification = feature_importance_class.head(10).sort_values(
    by="Importance",
    ascending=True
)

# Create graph
plt.figure(figsize=(10, 6))

plt.barh(
    top_classification["Feature"],
    top_classification["Importance"]
)

plt.title(
    "Top 10 Feature Importance - Diabetes Classification",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Permutation Importance (ROC-AUC)")
plt.ylabel("Features")

plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()

# Save graph
plt.savefig(
    "Q2_Classification_Feature_Importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Graph saved successfully!")


# In[26]:


import matplotlib.pyplot as plt

# Get the top 10 classification features
top_classification = feature_importance_class.head(10).sort_values(
    by="Importance",
    ascending=True
)

# Create the graph
plt.figure(figsize=(10, 6))

plt.barh(
    top_classification["Feature"],
    top_classification["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Top 10 Classification Feature Importance")
plt.tight_layout()

# Save graph
plt.savefig(
    "Q2_Classification_Feature_Importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Graph saved successfully!")


# In[27]:


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Select the best classification model
best_model_name = max(classification_results, key=lambda x: classification_results[x]["Accuracy"])

best_model = classification_models[best_model_name]

# Predict test data
y_pred = best_model.predict(X_test)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Plot confusion matrix
plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Diabetes", "Diabetes"],
    yticklabels=["No Diabetes", "Diabetes"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()

plt.savefig(
    "Q3_Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Best model:", best_model_name)
print("Confusion matrix saved successfully!")


# In[28]:


import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Select the best classification model
best_model_name = max(
    classification_results,
    key=lambda x: classification_results[x]["Accuracy"]
)

best_model = classification_models[best_model_name]

# Predict test data
y_pred = best_model.predict(X_test)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Diabetes", "Diabetes"]
)

fig, ax = plt.subplots(figsize=(7, 5))

display.plot(
    cmap="Blues",
    values_format="d",
    ax=ax
)

plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()

# Save graph
plt.savefig(
    "Q3_Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Best model:", best_model_name)
print("Confusion matrix saved successfully!")


# In[29]:


print("Type:", type(classification_results))
print("Number of results:", len(classification_results))

print("\nFirst classification result:")
print(classification_results[0])

print("\nSecond classification result:")
print(classification_results[1])


# In[30]:


import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Find the best classification model
best_result = max(
    classification_results,
    key=lambda r: r["Accuracy"]
)

best_model_name = best_result["Model"]

# Retrieve the trained model
best_model = classification_models[best_model_name]

# Predict test data
y_pred = best_model.predict(X_test)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(7, 5))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Diabetes", "Diabetes"]
)

disp.plot(
    cmap="Blues",
    values_format="d",
    ax=ax
)

plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()

# Save graph
plt.savefig(
    "Q3_Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Best model:", best_model_name)
print("Best accuracy:", best_result["Accuracy"])
print("Confusion matrix:")
print(cm)
print("Q3 graph saved successfully!")



# In[31]:


import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Find the best classification model by accuracy
best_result = max(
    classification_results,
    key=lambda r: r["Accuracy"]
)

best_model_name = best_result["Model"]

# Retrieve the trained model
best_model = class_models[best_model_name]

# Generate predictions
y_pred = best_model.predict(X_test_class_processed)

# Generate confusion matrix
cm = confusion_matrix(y_test_class, y_pred)

# Visualize confusion matrix
fig, ax = plt.subplots(figsize=(7, 5))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Diabetes", "Diabetes"]
)

disp.plot(
    cmap="Blues",
    values_format="d",
    ax=ax
)

plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()

# Save graph
plt.savefig(
    "Q3_Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Best model:", best_model_name)
print("Best accuracy:", best_result["Accuracy"])
print("Confusion matrix:")
print(cm)
print("Q3 graph saved successfully!")


# In[32]:


import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Predict using the trained CatBoost classification model
best_catboost = class_models["CatBoost"]
y_pred_catboost = best_catboost.predict(X_test_class_processed)

# Calculate confusion matrix
cm = confusion_matrix(y_test_class, y_pred_catboost)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Non-Diabetic", "Diabetic"]
)

fig, ax = plt.subplots(figsize=(7, 5))

display.plot(
    cmap="Blues",
    values_format="d",
    ax=ax
)

plt.title(
    "Confusion Matrix - CatBoost Classification",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()

# Save graph
plt.savefig(
    "Q2_CatBoost_Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Graph saved successfully!")


# In[ ]:
