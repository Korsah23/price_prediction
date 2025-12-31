import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv('Ecommerce Customers')

# Display the first few rows of the dataset
print(df.describe())

sns.jointplot(x='Time on Website', y='Yearly Amount Spent', data=df)
plt.show()

