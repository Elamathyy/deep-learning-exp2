#code:
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# 1. Load and preprocess the Fashion-MNIST dataset
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

# Reshape the data to fit the CNN input format (num_samples, height, width, channels)
X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255
X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255

# One-hot encode the labels (e.g., 5 -> [0, 0, 0, 0, 0, 1, 0, 0, 0, 0])
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# 2. Build the CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

# 3. Compile and train the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print("Training the model...")
model.fit(X_train, y_train, epochs=5, batch_size=32, validation_data=(X_test, y_test))

# 4. Evaluate the model on the test data
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {accuracy*100:.2f}%")

#code with output(screenshot):<img width="842" height="320" alt="Screenshot 2025-08-13 115846" src="https://github.com/user-attachments/assets/9ef64fa6-52d9-4eb9-a2e0-66c6768be4bd" />
<img width="632" height="477" alt="Screenshot 2025-08-13 115830" src="https://github.com/user-attachments/assets/e2cb4b49-7d98-49ae-ae9e-f1bf7d74694c" />
