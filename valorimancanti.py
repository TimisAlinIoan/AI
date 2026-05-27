from warnings import simplefilter

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

X=[[20,np.nan],
   [np.nan,'m'],
   [30,'f'],
   [35,'f'],
   [np.nan,np.nan]]
transformes=[
    ['age',SimpleImputer(strategy='median'),[0]],
     ['sex',SimpleImputer(strategy='constant',fill_value='n.d.'),[1]]
]
transformer=ColumnTransformer(transformes)
X=transformer.fit_transform(X)




print(X)
