import pandas as pd
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"]=data.target
print(df.head())
x=data.data
y=data.target
#splitting training and testing data
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split (x,y,test_size=0.2,random_state=42)
#creating the model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=10000)
#training
model.fit(x_train,y_train)
#making predictions
predictions = model.predict(x_test)
print(predictions)
#checking accuracy
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test,predictions)
print("Accuracy",accuracy)
#confusion matrix to predict correct cancer predictions
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test,predictions)
print(cm)
print("Actual",y_test[:10])
print("Predicted",predictions[:10])
