
steps2=[('scaler',StandardScaler()),('knn',KNeighborsClassifier())]
pipeline2=Pipeline(steps2)
parameters={"knn__n_neighbors":np.arange(1,50)}
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=21)
cv=GridSearchCV(pipeline2,param_grid=parameters)
cv.fit(X_train,y_train)
y_pred2=cv.predict(X_test)
print(cv.best_score_)
print(cv.best_params_)


#-----------------------Video------------------------------
#X_bmi=X[:,3]
#X_bmi=X_bmi.reshape(-1,1)
#-------------------Linear Regression ------------------------
#reg=LinearRegression()
#reg.fit(X_bmi,y)
#predictions=reg.predict(X_bmi)
#---------------------------------------------------------------
#plt.scatter(X_bmi,y)
#plt.plot(X_bmi,predictions)
#plt.ylabel("Blood Glucose (mb/dl)")
#plt.xlabel("Body Mass Index")
##plt.show()
#----------------------------------------------------------------------
#---------------------Video 2 -> Missing Values -> Imputation
#---------------------                          ->
#from sklearn.impute import SimpleImputer
#from sklearn.pipeline import Pipeline
#steps=[("Imputation",SimpleImputer()),("log_reg",LogisticRegression())]
#pipeline=Pipeline(steps)
#X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)
#pipeline.fit(X_train,y_train)
#pipeline.score(X_test,y_test)
#-------------------Pipeline-----------------------------------

#-----------------------Video3 -> Regularization--------------------------------------
#
