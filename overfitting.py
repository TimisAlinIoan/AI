from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
X=np.random.random(size=(100,5))

y=np.random.choice(['si','no'],size=100)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)
model=MLPClassifier(hidden_layer_sizes=[1],verbose=2)
model.fit(X_train,y_train)
p_train=model.predict(X_train)
p_test=model.predict(X_test)
acc_train=accuracy_score(y_train,p_train)
acc_test=accuracy_score(y_test,p_test)
print(acc_train)
print(acc_test)