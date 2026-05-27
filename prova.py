from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import numpy as np
from sklearn.model_selection import train_test_split
dataset=load_iris()

X=dataset['data']
Y=dataset['target']

x_train,x_test,y_train,y_test=train_test_split(X,Y)
model=DecisionTreeClassifier()

model.fit(x_train,y_train)
p_train=model.predict(x_train)
p=model.predict(x_test)
errore=accuracy_score(y_test,p)
print(errore)
print(np.mean(y_test))
errore=accuracy_score(y_train,p_train)
print(errore)
print(np.mean(y_train))
