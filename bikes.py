import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

file=pd.read_csv('hour.csv')
y=file['cnt']
columns_delete=['cnt','casual','registered','dteday','instant']
X=file.drop(columns_delete,axis=1)
print(y,X)
transfomer =[

['categorize',OneHotEncoder(),['hr','season','yr','mnth','weekday','weathersit']],
    ['scaler',RobustScaler(),['temp','atemp','hum','windspeed']],
]

ct = ColumnTransformer(transfomer,remainder='passthrough')
X=ct.fit_transform(X)
model=RandomForestRegressor(random_state=0,max_depth=500)
model.fit(X,y)
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
y_pred_train=model.predict(X_train)
mae_train=mean_absolute_error(y_train,y_pred_train)
mae=mean_absolute_error(y_test,y_pred)
print(mae)
print(mae_train)