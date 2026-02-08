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