import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv('/content/seattle-weather.csv')
print(df)

print(df.columns)
print('\n')
print(df.head(5))
print('\n')
print(df.info())
print('\n')
print(df.describe())
print('\n')
print(df.isnull().sum())
print('\n')
print(df['weather'].value_counts())

x = df[['precipitation','temp_max','temp_min','wind']]
y = df['weather']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

scale = StandardScaler()

x_train = scale.fit_transform(x_train)
x_test = scale.transform(x_test)

model = KNeighborsClassifier()

model.fit(x_train,y_train)

prediction = model.predict(x_test)

print("Predictions:", prediction)
print("Actual:", prediction)

new_data = pd.DataFrame({
    'precipitation': [0.0],
    'temp_max': [25.0],
    'temp_min': [15.0],
    'wind': [3.5]
})

new_data_scale = scale.transform(new_data)

predict_weather = model.predict(new_data_scale)

print("Predicted Weather:",predict_weather[0])