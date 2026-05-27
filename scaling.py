from mimetypes import knownfiles

from sklearn.datasets import load_wine
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler,StandardScaler,QuantileTransformer
from sklearn.metrics import accuracy_score
dataset=load_wine()
 #print(dataset['DESCR'])
scaler = QuantileTransformer()
model=KNeighborsClassifier()
y=dataset['target']
X=scaler.fit_transform(dataset['data'][:,[4,7]])

df=pd.DataFrame(X,columns=['magnesium','phenols'])
g=sns.scatterplot(data=df,x='magnesium',y='phenols')
#g.set(xlim=(-10,200),ylim=(-10,200))
#plt.show()



X=dataset['data']
y=dataset['target']
model.fit(X,y)
p=model.predict(X)
accuracy_notscaled=accuracy_score(y,p)
print(accuracy_notscaled)
X=dataset['data']
y=dataset['target']
scaler2=MinMaxScaler()
X=scaler2.fit_transform(X)

model2=KNeighborsClassifier()
model2.fit(X,y)
p=model2.predict(X)
scaled_accuracy=accuracy_score(y,p)
print(scaled_accuracy)
