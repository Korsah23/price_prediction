import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load the dataset
df = pd.read_csv('Ecommerce Customers')

# Display the first few rows of the dataset
#print(df.describe())

#sns.jointplot(x='Time on App', y='Yearly Amount Spent', data=df)
#sns.pairplot(df)

#sns.lmplot(x='Length of Membership', y='Yearly Amount Spent', data=df)
#plt.show()

# Split the data into training and testing sets
X = df[[ 'Length of Membership', 'Time on App', 'Time on Website', 'Avg. Session Length']]
y = df['Yearly Amount Spent']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=12)

# Create and train the linear regression model
lm = LinearRegression()
lm.fit(X_train, y_train)
#print("Coefficients:", lm.coef_)

# Make predictions on the test set
predictions = lm.predict(X_test)
#print(predictions)

# Evaluate the model
print('MAE:', mean_absolute_error(y_test, predictions))
print('MSE:', mean_squared_error(y_test, predictions))
print('RMSE:', np.sqrt(mean_squared_error(y_test, predictions)))

#sns.scatterplot(x=y_test, y=predictions)
#plt.xlabel('Y Test (True Value)')
#plt.ylabel('Predicted Y')
#plt.show()
