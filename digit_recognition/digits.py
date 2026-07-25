import pandas as pd
from sklearn.datasets import load_digits
digits = load_digits()
df = pd.DataFrame(digits.data)
print(df.head())
#splitting data
from sklearn.model_selection import train_test_split
x=digits.data
y=digits.target
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2, random_state=42)
#train model by knn neighbors
from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier()
model.fit(x_train,y_train)
#making predictions
predictions = model.predict(x_test)
print(predictions[:10])
#checking accuracy
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test,predictions)
print("Accuracy",accuracy)
#confusion matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, predictions)
print(cm)
print("Actual", y_test[:10])
print("predicted", predictions[:10])
