import string

from IPython.terminal.shortcuts.auto_suggest import accept_character
from sklearn.neighbors import KNeighborsClassifier
import pandas

from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
import seaborn as sns
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np
f=open("training_data.csv")
f1=open("input.txt")
rows={}
rows1={}
index=["1","2","3","4","5","6","7","8","9","10","11","12","13","14","15","16","17","18","19","20","21","22","23","24","25","26","27","28","29","30","materia"]

for i in range(0,len(index)):
    rows[index[i]]=[]
for i in range(0, len(index)-1):
    rows1[index[i]] = []
for a in f:
    ar=np.fromstring(a,sep=' ')

    for b in range(0,len(ar)):
        rows[index[b]].append(ar[b])
for a in f1:
    ar=np.fromstring(a,sep=' ')

    for b in range(0,len(ar)):
        rows1[index[b]].append(ar[b])

file_test=pd.DataFrame(data=rows1)
file=pd.DataFrame(data=rows)

y=file['materia']
X=file.drop('materia',axis=1)
X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=2)
model=models=MLPClassifier(hidden_layer_sizes=[75,75,50],max_iter=200,verbose=2,random_state=2)
model.fit(X_train,y_train)

p=model.predict(X_test)
p_test=model.predict(file_test)
p_train=model.predict(X_train)
print(accuracy_score(y_train,p_train))
print(accuracy_score(y_test,p))
out=open('output.txt','w')
print(p_test)
test=''
for i in p_test:
    test+=str(i)[0]+'\n'
test=test[0:len(test)-1]
out.write(test)







