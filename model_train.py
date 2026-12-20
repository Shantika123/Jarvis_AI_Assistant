import json
import os
import pickle

import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.layers import Dense, Embedding, GlobalAveragePooling1D, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

with open(os.path.join(BASE_DIR, "intents.json"), encoding="utf-8") as file:
    data = json.load(file)

training_sentences = []
training_labels = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        training_sentences.append(pattern)
        training_labels.append(intent["tag"])

label_encoder = LabelEncoder()
training_labels = label_encoder.fit_transform(training_labels)
number_of_classes = len(label_encoder.classes_)
print(f"{len(training_sentences)} training phrases, {number_of_classes} intents")

vocab_size = 1000
max_len = 20
oov_token = "<OOV>"
embedding_dim = 16

tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
tokenizer.fit_on_texts(training_sentences)
sequences = tokenizer.texts_to_sequences(training_sentences)
padded_sequences = pad_sequences(sequences, truncating="post", maxlen=max_len)

model = Sequential([
    Input(shape=(max_len,)),
    Embedding(vocab_size, embedding_dim),
    GlobalAveragePooling1D(),
    Dense(16, activation="relu"),
    Dense(16, activation="relu"),
    Dense(number_of_classes, activation="softmax"),
])

model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.summary()

history = model.fit(padded_sequences, np.array(training_labels), epochs=500, verbose=0)
print(f"Final training accuracy: {history.history['accuracy'][-1]:.3f}")
print("(This is accuracy on the training phrases; the dataset is too small for a separate test set.)")

model.save(os.path.join(MODEL_DIR, "chat_model.h5"))

with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "wb") as f:
    pickle.dump(tokenizer, f, protocol=pickle.HIGHEST_PROTOCOL)

with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as encoder_file:
    pickle.dump(label_encoder, encoder_file, protocol=pickle.HIGHEST_PROTOCOL)

print("Model, tokenizer and label encoder saved to the model/ folder.")
