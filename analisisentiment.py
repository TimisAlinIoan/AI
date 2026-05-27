import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score
file=pd.read_csv('analisi.csv')

X=file['text']
Y=file['tag']
vettore=CountVectorizer(ngram_range=(1,2))
X=vettore.fit_transform(X)

model=BernoulliNB()
x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.4)
model.fit(x_train,y_train)
y_test_pred=model.predict(x_train)
y_pred=model.predict(x_test)
print(y_test_pred)
print(accuracy_score(y_train,y_test_pred))
print(y_pred)
print(accuracy_score(y_test,y_pred))