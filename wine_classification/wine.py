import pandas as pd
from sklearn.datasets import load_wine
wine = load_wine()
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df["target"]=wine.target
print(df.head())
#splitting
from sklearn.model_selection import train_test_split
x=wine.data
y=wine.target

x_train, x_test,y_train, y_test = train_test_split(x,y, test_size=0.2,random_state=42)
#train the model
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()

model.fit(x_train, y_train)
#prediction
predictions = model.predict(x_test)
print(predictions)
#checking accuracy
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, predictions)
print("accuracy", accuracy)
print("predicted classes", predictions)
print("actual classes", y_test)

