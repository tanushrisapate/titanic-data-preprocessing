import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("../data/Titanic-Dataset.csv")
df.head()

df.tail()

print(df.shape)

df.columns

df.info()

df.describe()

df.isnull().sum()

plt.figure(figsize=(12,8))
sns.heatmap(df.isnull(),cmap="viridis")
plt.title("Missing values Values")
plt.show()

df["Age"].fillna(df["Age"].median(),inplace=True)

df["Embarked"].fillna(df["Embarked"].mode()[0],inplace=True)

df.isnull().sum()

df.drop("Cabin",axis=1,inplace=True)

df

df.duplicated().sum()

sns.boxplot(x=df["Age"])
plt.show()

sns.boxplot(x=df["Fare"])
plt.show()

#Remove Outliers using IQR Method
Q1=df["Age"].quantile(0.25)
Q3=df["Age"].quantile(0.75)

IQR=Q3-Q1

lower=Q1-1.5*IQR
upper=Q3+1.5*IQR

df=df[(df["Age"]>=lower) & (df["Age"] <=upper)]

sns.boxplot(x=df["Age"])
plt.show()

#Remove Outliers using IQR Method
Q1=df["Fare"].quantile(0.25)
Q3=df["Fare"].quantile(0.75)

IQR=Q3-Q1

lower=Q1-1.5*IQR
upper=Q3+1.5*IQR

df=df[(df["Fare"]>=lower) & (df["Fare"] <=upper)]

sns.boxplot(x=df["Fare"])
plt.show()

df["Sex"]=df["Sex"].replace("male",0)
df["Sex"]=df["Sex"].replace("female",1)

df["Embarked"]=df["Embarked"].replace("S",0)
df["Embarked"]=df["Embarked"].replace("C",1)
df["Embarked"]=df["Embarked"].replace("Q",2)

df

#lab2

#Univariate analysis
plt.figure(figsize=(6,4))
sns.histplot(x=df["Age"],bins=20,kde=True)

plt.title("Age Distribution")
plt.show()

#univariate analysis
sns.countplot(x="Sex",data=df)
plt.title("Gender Counter")
plt.show()

#Univariate analysis
plt.figure(figsize=(6,4))
sns.histplot(x=df["Embarked"],bins=20,kde=True)

plt.title("Embarked Distribution")
plt.show()

#biivariate analysis
sns.countplot(x="Sex",hue="Survived",data=df)
plt.title("Gender vs Survival")
plt.show()

sns.scatterplot(x="Age",y="Fare",data=df)
plt.title("Age vs Fare")
plt.show()

#Multivariate analysis
plt.figure(figsize=(10,6))

numeric_df=df.select_dtypes(include=['number'])

sns.heatmap(numeric_df.corr(),annot=True,cmap="viridis")

plt.show()

#viridis,plasma,inferno,magma,cividis

#Feature Scaling
X=df.drop("Survived",axis=1)
y=df["Survived"]

X=X.drop(["PassengerId","Name","Ticket"],axis=1)

#Standard Scaling
from sklearn.preprocessing import StandardScaler

scaler=StandardScaler()

X[["Age","Fare"]]=scaler.fit_transform(X[["Age","Fare"]])

X.head(15)

#Train Test Split
from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.20,random_state=42)

print("Training state:",X_train.shape)
print("Testing state:",X_test.shape)

print(X_train.head())


