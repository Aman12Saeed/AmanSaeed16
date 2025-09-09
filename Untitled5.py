#!/usr/bin/env python
# coding: utf-8

# In[24]:


#GET BASE KNOWLEDGE 

import pandas as pd
# import pandas to load and process spreadsheet-type data

TourismIndustries_dataset=pd.read_csv('C:\\Users\\NEW LIFE\\Desktop\\AmanSaeed\\TourismIndustries.csv',encoding='latin1') 

# load a medical dataset.

TourismIndustries_dataset


# In[26]:


set(TourismIndustries_dataset['Basic data and indicators'])


# In[27]:


#SPLIT DB  


from sklearn.model_selection import train_test_split

# use the function to split the data, get 30% for testing and 70% for training.
train_data, test_data = train_test_split(TourismIndustries_dataset, test_size=0.03, random_state=42)

#print the shapes (rows x columns) of the two datasets
print(train_data.shape)
print(test_data.shape)


# In[43]:



#CREATE MODEL


from sklearn.tree import DecisionTreeClassifier
features= ['C.', 'S.', 'C. & S.', 'Basic data and indicators', 'Unnamed: 4',
       'Unnamed: 5', 'Unnamed: 6', 'Unnamed: 7', 'Units', 'Notes', '1995',
       '1996', '1997', '1998', '1999', '2000', '2001', '2002', '2003', '2004',
       '2005', '2006', '2007', '2008', '2009', '2010', '2011', '2012', '2013',
       '2014', '2015', '2016', '2017', '2018', '2019', '2020', '2021', '2022',
       'Unnamed: 38']
target='Basic data and indicators'
# create a Decision Tree Classifier
model=DecisionTreeClassifier(random_state=1)

# get the diagnosis column, to be used as the classification target
train_diagnoses=train_data['1996']

# drop the diagnosis column to get only the symptoms
train_data_cleand=()train_data.dropna
train_patient_symptoms=train_data_cleand[features]
train_diagnoses=train_data_cleand[target]
#train_patient_symptoms=train_data.drop(columns=['1996'])

# build a decision tree
model.fit(train_patient_symptoms, train_diagnoses)

# return the trained model
 


# In[29]:


print(train_data.columns)


# In[44]:


#TEST DATA


# functions used to evaluate a classifier
from sklearn.metrics import accuracy_score,confusion_matrix

# drop the diagnosis column to get only the symptoms
test_patient_symptoms=test_data.drop(columns=['1996'])

# get the diagnosis column, to be used as the classification target
test_diagnoses=test_data['1996']

# guess the most likely diagnoses
pred=model.predict(test_patient_symptoms)
print(pred)
#print the achieved accuracy score
accuracy_score(test_diagnoses,pred)


# In[47]:


confusion_matrix(test_diagnoses,1996)


# In[ ]:




