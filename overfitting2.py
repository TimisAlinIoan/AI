import numpy as np
np.random.seed(0)
from matplotlib import pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

import seaborn as sns

from analisisentiment import model

X=np.arange(0,10,0.2)
n=len(X)
y=np.cos(X)+(2*np.random.random(n))
X=np.expand_dims(X,axis=1)
models=MLPRegressor(hidden_layer_sizes=[100,100,100,100],max_iter=10000,tol=0,early_stopping=False,n_iter_no_change=10000,verbose=2)

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)
models.fit(X_train,y_train)
p_train=models.predict(X_train)
p_test=models.predict(X_test)
p=models.predict(X)
score=mean_absolute_error(y_train,p_train)
score2=mean_absolute_error(y_test,p_test)

print(score,score2)

sns.scatterplot(x=X_train[:,0],y=y_train)
sns.scatterplot(x=X_test[:,0],y=y_test)
sns.lineplot(x=X[:,0],y=p)
plt.show()