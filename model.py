import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# sample dataset
data = {
    "funding":[10000,50000,20000,80000,120000,30000,90000,15000],
    "employees":[5,20,10,50,80,15,60,8],
    "age":[1,3,2,5,6,2,4,1],
    "success":[0,1,0,1,1,0,1,0]
}

df = pd.DataFrame(data)

X = df.drop("success", axis=1)
y = df["success"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train,y_train)

pickle.dump(model, open("model.pkl","wb"))

print("Model trained & saved")
