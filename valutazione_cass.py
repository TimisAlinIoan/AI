import numpy as np
import scikitplot as skplot
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,classification_report
labels=['cronaca','politica','sport']
def randomize(v,lav,prob=0.2):
    v2=[]
    for el in v:
        if np.random.random()>prob:
            v2.append(el)
        else:
            v2.append(np.random.choice(lav))
    return v2
y=np.random.choice(labels,1000)
p= randomize(y,labels)
accuracy=accuracy_score(y,p)
print(accuracy)
report=classification_report(y,p)
print(report)
#precisione= meno sensibile, pero quando becca è vero recall=maggioranza dei casi si sono giusti ma si porta anche falsi positivi
skplot.metrics.plot_confusion_matrix(y,p)
plt.show()