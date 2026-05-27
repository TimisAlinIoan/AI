import numpy as np
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
import seaborn as sns
import matplotlib.pyplot as plt

y=np.random.random(size=100)*10
errors=y**2*(2*(np.random.random(size=100))-1)
p=y+errors
mem=mean_squared_error(y,p)
mean=mean_absolute_error(y,p)
r2=r2_score(y,p)
print('Mean squared error: ',mean_squared_error(y,p))
print('Mean absolute error: ',mean_absolute_error(y,p))
print('R^2: ',r2)
#mean absoulte=assoulto e poi media ssquared invece alla seconda e non assoluto, r2 tra 1 e - infinito in cui 0 prestazione banale

res=y-p
sns.scatterplot(x=y,y=res)
plt.show()
