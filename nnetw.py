import sys
import pandas as pd
import matplotlib
import numpy as np
import scipy as sp
import IPython
import sklearn
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score, KFold
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
#--------------------Read data from csv---------------------
df=pd.read_csv("cheeses.csv")

#-----------------------------------------------------------
key_col=df.keys()
print(key_col)
#----------------------- Paso a numéricas las categóricas para Pytorch---------
#df_encoded = pd.get_dummies(df, columns=['milk','fat_content', 'calcium_content', 'texture', 'rind', 'color', 'flavor', 'aroma'])
#_------------------------- Descarto las irrelevantes como url o país----------------
df = df.drop(['flavor','cheese','rind','fat_content', 'calcium_content', 'country','url','region','family','vegetarian', 'vegan', 'synonyms', 'alt_spellings', 'producers'],axis=1)

df=df.loc[df.milk.isin(['cow','goat','sheep'])]
#df=df.loc[df.texture.isin(['brittle','buttery','chalky','chewy','close','compact','creamy','crumbly','dense','dry','dry, firm','elastic','firm','flaky','fluffy','grainy','runny','semi firm','smooth','soft','supple'])]

df=df.dropna()
print(df.head())
print(df.shape)
#---------------------------------------------------------------------------------------
#-------------------- Elimino de la base de datos X_df el tipo (type) que será target 
X_df=df.drop(['type'],axis=1)
#print(X_df.head())
#----------------------------------------------------------------------------------------
#--------------------------- Defino X,y -----------------------------
X=X_df.values
y_df=df['type']
y=y_df.values 



# ---------------------------------------------------------------------
#------------------------- Dejo para mirar las características (columnas)
#['cheese', 'url', 'milk', 'country', 'region', 'family', 'type', 'fat_content', 'calcium_content', 'texture', 'rind', 'color', 'flavor', 'aroma', 'vegetarian', 'vegan', 'synonyms', 'alt_spellings', 'producers']
#-----------------------------------------------------------------------------
#---------------------------- Miro cuantos de cada tipo (type)------------------------

df_milk= df['milk'].value_counts().sort_index()
df_type= df['type'].value_counts().sort_index()
df_texture= df['texture'].value_counts().sort_index()
#df_flavor= df['flavor'].value_counts().sort_index()
df_color= df['color'].value_counts().sort_index()
#df_aroma= df['aroma'].value_counts().sort_index()

#----------------------------------------------------------------------------------------------

print(df.keys())
print(df_milk.keys)
print(df_milk.values)
print(df_type.keys)
print(df_type.values)

text=np.array(df_texture.keys())

for item in text:
    if len(item)>10:
        print(item)

#print(df_color.keys)
#print(df_color.values)
#print(df_aroma)
#df_encoded = pd.get_dummies(df, columns=['type','texture','color'])
#print(df_encoded.head())

#csv_string = df.to_csv(index=False)
#print(csv_string)

