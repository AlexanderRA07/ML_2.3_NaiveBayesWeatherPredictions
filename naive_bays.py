#-------------------------------------------------------------------------
# AUTHOR: your name
# FILENAME: naive_bayes.py
# SPECIFICATION: Train a Gaussian Naive Bayes classifier on weather_training.csv
#                and output predictions for weather_test.csv instances where
#                classification confidence is >= 0.75.
# FOR: CS 4210- Assignment #2
# TIME SPENT: how long it took you to complete the assignment
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.naive_bayes import GaussianNB
import pandas as pd

dbTraining = []
dbTest = []

# Encoding maps
outlook_map     = {'Sunny': 1, 'Overcast': 2, 'Rain': 3}
temperature_map = {'Cool': 1, 'Mild': 2, 'Hot': 3}
humidity_map    = {'Normal': 1, 'High': 2}
wind_map        = {'Weak': 1, 'Strong': 2}
label_map       = {'Yes': 1, 'No': 2}
label_reverse   = {1: 'Yes', 2: 'No'}

#Reading the training data using Pandas
df = pd.read_csv('weather_training.csv')
for _, row in df.iterrows():
    dbTraining.append(row.tolist())

#Transform the original training features to numbers and add them to the 4D array X.
#For instance Sunny = 1, Overcast = 2, Rain = 3, X = [[3, 1, 1, 2], [1, 3, 2, 2], ...]]
#--> add your Python code here
X = [
    [outlook_map[row[1]], temperature_map[row[2]], humidity_map[row[3]], wind_map[row[4]]]
    for row in dbTraining
]

#Transform the original training classes to numbers and add them to the vector Y.
#For instance Yes = 1, No = 2, so Y = [1, 1, 2, 2, ...]
#--> add your Python code here
Y = [label_map[row[5]] for row in dbTraining]

#Fitting the naive bayes to the data using smoothing
#--> add your Python code here
clf = GaussianNB(var_smoothing=1e-9)
clf.fit(X, Y)

#Reading the test data using Pandas
df = pd.read_csv('weather_test.csv')
for _, row in df.iterrows():
    dbTest.append(row.tolist())

#Printing the header of the solution
#--> add your Python code here
print(f"{'Day':<8} {'Outlook':<10} {'Temperature':<13} {'Humidity':<10} {'Wind':<8} {'PlayTennis':<12} {'Confidence'}")

#Use your test samples to make probabilistic predictions. For instance: clf.predict_proba([[3, 1, 2, 1]])[0]
#--> add your Python code here
for data in dbTest:
    test_features = [[outlook_map[data[1]], temperature_map[data[2]], humidity_map[data[3]], wind_map[data[4]]]]
    probabilities = clf.predict_proba(test_features)[0]
    confidence = max(probabilities)
    if confidence >= 0.75:
        predicted_label = label_reverse[clf.predict(test_features)[0]]
        print(f"{str(data[0]):<8} {data[1]:<10} {data[2]:<13} {data[3]:<10} {data[4]:<8} {predicted_label:<12} {confidence:.2f}")
