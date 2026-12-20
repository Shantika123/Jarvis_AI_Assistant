# Jarvis AI – Python Voice Assistant with a Trained Intent Model

Jarvis is a **voice assistant for Windows** built in Python. It listens to spoken commands, works out what the user wants, and acts on it: opening apps and websites, searching Google, reporting the weather and system status, answering questions, playing music and holding simple conversations.

It combines **rule-based command handling** for actions with a **neural-network intent classifier** (TensorFlow/Keras) that I trained on my own dataset for general conversation.

---

## How It Works

```
Microphone → Speech-to-text (Google Speech Recognition)
           → Command matching (whole-word rules for actions)
           → If no rule matches: trained intent model (Keras) → response from intents.json
           → Text-to-speech reply (pyttsx3) + action (browser, app, API ...)
```

- **Intent model:** Embedding → Global Average Pooling → Dense layers, trained on 108 phrases across 22 intents (`intents.json`).
- **Safety check:** the model only answers when it is confident (≥ 60%) **and** recognises at least half the words; otherwise Jarvis asks the user to rephrase instead of guessing.

---

## Features

- Voice commands and spoken replies
- Open websites: Google, YouTube, Gmail, Stack Overflow, news, social media
- Google search by voice (`"search python decorators"`)
- Open and close Calculator, Notepad and Paint
- Volume up / down / mute
- Weather for any city (OpenWeatherMap API)
- Computational and general questions (WolframAlpha API)
- CPU and battery status
- University timetable for the current day
- Music playback and supportive replies when the user feels low
- General conversation through the trained intent model

---

## Tech Stack

Python · TensorFlow/Keras · scikit-learn · SpeechRecognition · PyAudio · pyttsx3 · pyautogui · pygame · psutil · requests · WolframAlpha API · OpenWeatherMap API

---

## Project Structure

```
main.py            The voice assistant
model_train.py     Trains the intent classification model
model_test.py      Test the intent model by typing messages
intents.json       Training data: intents, example phrases and responses
model/             Trained model (chat_model.h5, tokenizer.pkl, label_encoder.pkl)
music/             Put your own music files here (ignored by Git)
.env.example       Template for your API keys
requirements.txt   Python dependencies
```

---

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/jarvis-ai.git
   cd jarvis-ai
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add your API keys** (needed only for weather and questions)
   - Copy `.env.example` to a new file named `.env`
   - Put your own OpenWeatherMap key and WolframAlpha App ID in it

4. **(Optional) Retrain the intent model** after editing `intents.json`:
   ```bash
   python model_train.py
   ```

5. **Run Jarvis**
   ```bash
   python main.py
   ```

Requirements: Windows (uses the SAPI5 voice and Windows apps), Python 3.9+, a microphone, and an internet connection for speech recognition.

---

## Example Commands

- "Open YouTube" · "Search machine learning projects"
- "What's the weather?" · "What time is it?"
- "Open Notepad" / "Close Notepad"
- "System condition" · "What's my schedule?"
- "Tell me a joke" · "Who are you?" · "Goodbye"

---

## Security Notes

- **No secrets in code:** API keys are read from environment variables (`.env`), which is excluded from Git.
- **Allow-listed actions:** only a fixed list of apps can be opened or closed, and process commands run without a shell, so spoken text can never be executed as a command.
- **Safe URLs:** search terms and city names are URL-encoded before being sent.
- **Whole-word matching:** commands match complete words, so "this" no longer triggers "hi" and "task" no longer triggers "ask".

---

## Known Limitations

- The intent model is trained on a small dataset (108 phrases), so it can still be over-confident on unfamiliar sentences that share common words (e.g. "I know Python"). More training data, or an LLM-based intent detector, would improve this.
- Speech recognition uses Google's online service, so it needs internet access and may mishear words in noisy rooms.
- Windows-only in its current form.

---

## Future Improvements

- Larger intent dataset and a held-out test set for evaluation
- Wake-word detection ("Hey Jarvis")
- Offline speech recognition
- LLM integration with guardrails against prompt injection
