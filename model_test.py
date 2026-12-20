import json
import os
import pickle
import random

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

with open(os.path.join(BASE_DIR, "intents.json"), encoding="utf-8") as file:
    data = json.load(file)

model = load_model(os.path.join(MODEL_DIR, "chat_model.h5"))

with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "rb") as f:
    tokenizer = pickle.load(f)

with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as encoder_file:
    label_encoder = pickle.load(encoder_file)

print("Type a message to test the intent model (type 'quit' to stop).")
while True:
    input_text = input("Enter your command-> ").strip()
    if input_text.lower() in ("quit", "exit"):
        break
    if not input_text:
        continue

    padded = pad_sequences(tokenizer.texts_to_sequences([input_text]), maxlen=20, truncating="post")
    result = model.predict(padded, verbose=0)[0]
    index = int(np.argmax(result))
    tag = label_encoder.inverse_transform([index])[0]

    for intent in data["intents"]:
        if intent["tag"] == tag and intent["responses"]:
            print(f"[intent: {tag}, confidence: {result[index]:.2f}] {random.choice(intent['responses'])}")
            break
