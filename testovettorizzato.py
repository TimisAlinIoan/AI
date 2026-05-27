from sklearn.feature_extraction.text import CountVectorizer
X=[
    'ciao sono io',
    'miao sono un gatto',
    'ok no'

]
vectorizer=CountVectorizer()

vectorizer.fit(X)
X=vectorizer.transform(X)

print(vectorizer.get_feature_names_out())
print(X.todense())
