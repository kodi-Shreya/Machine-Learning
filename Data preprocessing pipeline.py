import numpy as np #Array

import matplotlib.pyplot as plt

import pandas as pd

dataset = pd.read_csv(r"C:\Users\Sonu\OneDrive\Desktop\NIT\13th- ML\13th- ML\5. Data preprocessing\Data.csv")

X = dataset.iloc[:,:-1].values

y = dataset.iloc[:,3].values 

from sklearn.impute import SimpleImputer #SPYDER 4
imputer = SimpleImputer() 

imputer = imputer.fit(X[:,1:3])

X[:,1:3] = imputer.transform(X[:,1:3])

# To convert categorical to numerical we use labelencoder(Transformer)
from sklearn.preprocessing import LabelEncoder

labelencoder_X = LabelEncoder()

labelencoder_X.fit_transform(X[:,0])
X[:,0] = labelencoder_X.fit_transform(X[:,0]) 

labelencoder_y = LabelEncoder()
y = labelencoder_y.fit_transform(y) 

#Splitting the dataset in training set & testing set
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,train_size=0.8,test_size=0.2,random_state=0)

