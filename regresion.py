import sys
import pandas as pd
import matplotlib
import numpy as np
import scipy as sp
import IPython
import sklearn
#import mglearn
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score, KFold


diabetes_df=pd.read_csv("diabetes.csv")

#-----------Cargo base de datos---------------
diabetes_df=diabetes_df.loc[(diabetes_df.Glucose!=0)&(diabetes_df.BMI!=0)]
print(diabetes_df.keys())
print(diabetes_df)
X_df=diabetes_df.drop(["Outcome","Pregnancies", "SkinThickness","DiabetesPedigreeFunction"],axis=1)
X=X_df.values
y=diabetes_df["Outcome"].values

#---------------------Pipeline----------------------- 
print("Kneibors\n")
steps=[('scaler',StandardScaler()),('knn',KNeighborsClassifier(n_neighbors=7))]
pipeline=Pipeline(steps)

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=21)

knn_scaled=pipeline.fit(X_train,y_train)
y_pred=knn_scaled.predict(X_test)
print(knn_scaled.score(X_test,y_test))
"""
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test =scaler.fit_transform(X_test)
"""
print("Cross validation\n")
#**********************************************************
kf=KFold(n_splits=6,shuffle=True,random_state=42)
reg=LinearRegression()
cv_results=cross_val_score(reg,X,y,cv=kf)
print(cv_results)
#*****************************Ver donde va...**********************
print("Logistic Regression\n")
logreg=LogisticRegression()
 #X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)
logreg.fit(X_train,y_train)
y_pred=logreg.predict(X_test)
print("Training set score: {:.3f}".format(logreg.score(X_train, y_train)))
print("Test set score: {:.3f}".format(logreg.score(X_test, y_test)))

y_pred_probs=logreg.predict_proba(X_test)[:,1]
print("vbalores de probabilidad\n")
print(y_pred_probs[0])

from sklearn.metrics import roc_curve
fpr,tpr,thr=roc_curve(y_test,y_pred_probs)
plt.plot([0,1],[0,1],'k--')
plt.plot(fpr,tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Logistic Regression ROC Curve")
plt.show()
from sklearn.metrics import roc_auc_score
print("Roc auc score\n")
print(roc_auc_score(y_test,y_pred_probs))

# #-----------------------Precision----------------
# #---------------    true pos/(true pos + false pos)
# #----------------------------------------------------
# #-----------------------Recall-------------------------
# #--------------     true pos/(true pos + false neg)
# #--------------F1 score= 2*precision * recall/(presition+recall)

from sklearn.metrics import classification_report, confusion_matrix

knn=KNeighborsClassifier(n_neighbors=7)
#X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.4,random_state=42) 
knn.fit(X_train,y_train)
y_pred=knn.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

reg_all=LinearRegression()
reg_all.fit(X_train,y_train)
y_pred=reg_all.predict(X_test)

#------------R-squared-------------------------
score=reg_all.score(X_test,y_test)
from sklearn.metrics import root_mean_squared_error as rms
print(rms(y_test,y_pred))
###-----------------Ridge---------------------------------------
from sklearn.linear_model import Ridge
scores=[]
for alpha in [0.1,1.0,10.0,100.0,1000.0]:
    ridge=Ridge(alpha=alpha)
    ridge.fit(X_train,y_train)
    y_pred=ridge.predict(X_test)
    scores.append(ridge.score(X_test,y_test))
print(scores)
###----------Lasso---------------
from sklearn.linear_model import Lasso
##-----------------------------------------------
##
names=X_df.columns
lasso=Lasso(alpha=0.1)
lasso_coef=lasso.fit(X,y).coef_
plt.bar(names,lasso_coef)
plt.xticks(rotation=45)
plt.show()
##
#---------------------Encoding--------------
#df_dum =pd.get_dummies(df["feature_alguna"], drop_first=True)
# si no le dot "el fature" se lo hace a todos
#df_dumm=pd.concat([df,df_dum],axis=1)
#df_dummies=df_dumm.drop("feature_alguna",axis=1)

