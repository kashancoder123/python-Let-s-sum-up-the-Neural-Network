import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

# LogicBotL "Let's create some house data!"
# Each house has [size, rooms, age]
X = np.array([
    [1200, 3, 10],
    [1500, 4, 5],
    [800, 2, 20],
    [2000, 5, 2],
    [1800, 4, 8]
])

# LogicBot: "These are the prices I learned from!"
y = np.array([75, 95, 45, 150, 120])

# LogicBot: "Now I will build my tiny brain!"
model = keras.Sequential([
    layers.Dense(32, activation='relu'),
    layers.Dense(16, activation='relu'),
    layers.Dense(1)
])

# LogicBot: "I will get ready to learn!"
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# LogicBot: "Let me study the house data!"
model.fit(X, y, epochs=500, verbose=1)

# LogicBot: "Now I can predict house prices!"
new_houses = np.array([[1600, 3, 7]])
price = model.predict(new_houses)

print("logicBotL: The predicted price is:",  price[0][0])