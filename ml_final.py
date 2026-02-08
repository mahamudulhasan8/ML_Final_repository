import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#sklearn preprocessing

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


#Regression model
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


from sklearn.ensemble import VotingRegressor, StackingRegressor
from sklearn.metrics import roc_curve, auc

#metrices

from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error

import warnings
warnings.filterwarnings("ignore")

df = pd. read_csv("diabetes.csv")

print("First 10 rows of diabetes dataset:")
df.head(10)

df.shape

print("Missing values per column:")
df.isnull().sum()

print(df.dtypes)

"""## Scaling"""

# Features & target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

"""## Train-test split"""

X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2,random_state=42,stratify=y)

# Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

"""## outlier detection"""

# Visualize some numeric columns
numeric_cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"]
plt.figure(figsize=(12, 6))
sns.boxplot(data=df[numeric_cols])
plt.title("Boxplots for selected numeric features")
plt.show()

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

# Cap outliers
plt.figure(figsize=(12, 6))
sns.boxplot(data=df[numeric_cols])
plt.title("Boxplots after outlier capping")
plt.show()

"""## feature engineering"""

df['Insulin_Glucose_Ratio'] = df['Insulin'] / (df['Glucose'] + 1)

"""diabetes is closely related to the interaction between insulin and glucose levels, an interaction-based feature was engineered using the insulin_glucose ratio. This derived feature captures the relative effectiveness of insulin in regulating blood glucose. By transforming raw numerical variables into a more informative representation, the model can better learn underlying physiological patterns. As a result, this feature engineering step contributes to improved predictive performance and model interpretability."""

df[['Insulin', 'Glucose', 'Insulin_Glucose_Ratio']].head()

df.columns

df['Insulin_Glucose_Ratio'].describe()

"""## pipeline"""

num_transformer = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]
)
num_transformer

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, X.columns)
    ]
)


model_to_train = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}

#Model Training & Evaluation
result = []

for name, model in model_to_train.items():

    # create full pipeline with preprocessor
    pipe = Pipeline(
        [
            ('preprocessor', preprocessor),
            ('model', model)
        ]
    )

    # train
    pipe.fit(X_train, y_train)

    # predict
    y_pred = pipe.predict(X_test)

    # evaluate (classification metrics)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    result.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1
    })

# results dataframe
results_df = pd.DataFrame(result).sort_values("F1 Score", ascending=False)

print(results_df)

"""## Visualization"""

best_model_name = results_df.iloc[0]['Model']
best_model_obj = model_to_train[best_model_name]

#fit the best model

final_pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('model', best_model_obj)
])

final_pipe.fit(X_train, y_train)
y_final_pred = final_pipe.predict(X_test)

"""## Confusion Matrix"""

cm = confusion_matrix(y_test, y_final_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title(f"Confusion Matrix - {best_model_name}")

plt.show()

"""## ROC Curve"""

y_prob = final_pipe.predict_proba(X_test)[:,1]

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7,6))
plt.plot(fpr, tpr, color='darkorange', label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0,1], [0,1], color='navy', linestyle='--')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'ROC Curve - {best_model_name}')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()

"""## Cross Valiadation"""

from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(final_pipe,X,y,cv=5,scoring='f1')

print("Cross Validation F1 Scores:", cv_scores)

print("Mean F1 Score:", cv_scores.mean())

print("Standard Deviation:", cv_scores.std())

"""## Hyperparameter Tuning"""

rf_pipeline = Pipeline(
    [
        ('preprocessor', preprocessor),
        ('model', RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ]
)

# define the grid

param_grid = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [None, 10, 20],
    'model__min_samples_split': [2, 5]
}

from sklearn.model_selection import GridSearchCV
grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=2
)

grid_search.fit(X_train, y_train)

"""## Best Model Selection"""

print("Best F1 Score:", grid_search.best_score_)

print("Best Parameters:", grid_search.best_params_)

"""## Model Performance Evaluation"""

y_test_pred = best_model_obj.predict(X_test)

cm = confusion_matrix(y_test, y_test_pred)

TN, FP, FN, TP = cm.ravel()

print("Confusion Matrix:")
print(cm)

accuracy = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP)
recall = TP / (TP + FN)
f1 = 2 * (precision * recall) / (precision + recall)

print("\nModel Performance Metrics:")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)

"""## Save model"""

import pickle

best_model = grid_search.best_estimator_
with open('final_model.pkl', 'wb') as file:
    pickle.dump(best_model, file)

with open('final_model.pkl', 'rb') as file:
    loaded_model = pickle.load(file)

y_test_pred = best_model.predict(X_test)