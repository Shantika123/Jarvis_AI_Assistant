import datetime
import json
import os
import pickle
import random
import re
import subprocess
import time
import webbrowser
from urllib.parse import quote_plus

import numpy as np
import psutil
import pyautogui
import pygame
import pyttsx3
import requests
import speech_recognition as sr
import wolframalpha
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------- Configuration ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Load API keys from a .env file if python-dotenv is installed (keys are never written in the code)
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, ".env"))
except ImportError:
    pass

OPENWEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY")
WOLFRAM_APP_ID = os.environ.get("WOLFRAM_APP_ID")
MUSIC_DIR = os.environ.get("MUSIC_DIR", os.path.join(BASE_DIR, "music"))
MUSIC_EXTENSIONS = (".mp3", ".wav", ".ogg")

# The intent model must be at least this confident before Jarvis uses its answer
INTENT_CONFIDENCE = 0.6
MAX_LEN = 20

# ---------------- Intent model ----------------

with open(os.path.join(BASE_DIR, "intents.json"), encoding="utf-8") as file:
    data = json.load(file)

model = load_model(os.path.join(MODEL_DIR, "chat_model.h5"))

with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "rb") as f:
    tokenizer = pickle.load(f)

with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as encoder_file:
    label_encoder = pickle.load(encoder_file)


def known_word_ratio(text):
    """Share of words the model saw during training (index 1 is the <OOV> 'unknown word' token)."""
    seq = tokenizer.texts_to_sequences([text])[0]
    if not seq:
        return 0.0
    return sum(1 for token in seq if token != 1) / len(seq)


def predict_intent(text):
    """Return (tag, confidence) predicted by the trained intent model."""
    padded = pad_sequences(tokenizer.texts_to_sequences([text]), maxlen=MAX_LEN, truncating="post")
    result = model.predict(padded, verbose=0)[0]
    index = int(np.argmax(result))
    return label_encoder.inverse_transform([index])[0], float(result[index])


def intent_response(tag):
    for intent in data["intents"]:
        if intent["tag"] == tag and intent["responses"]:
            return random.choice(intent["responses"])
    return None


# ---------------- Speech ----------------

def initialize_engine():
    engine = pyttsx3.init("sapi5")
    voices = engine.getProperty("voices")
    if len(voices) > 1:  # not every computer has a second voice installed
        engine.setProperty("voice", voices[1].id)
    rate = engine.getProperty("rate")
    engine.setProperty("rate", rate - 50)
    volume = engine.getProperty("volume")
    engine.setProperty("volume", min(1.0, volume + 0.25))
    return engine


def speak(text):
    print(f"Jarvis: {text}")
    engine = initialize_engine()
    engine.say(text)
    engine.runAndWait()


def command():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        r.pause_threshold = 1
        audio = r.listen(source)

    try:
        print("Recognizing...")
        query = r.recognize_google(audio, language="en-in")
        print(f"User said: {query}\n")
    except Exception:
        speak("Pardon me, please say that again.")
        return ""
    return query


# ---------------- Helpers ----------------

def has_phrase(query, *phrases):
    """True if any phrase appears as WHOLE words in the query.

    Plain `"hi" in query` also matches "this" or "which"; word boundaries (\\b) prevent that.
    """
    return any(re.search(r"\b" + re.escape(p) + r"\b", query) for p in phrases)


def cal_day():
    return datetime.datetime.today().strftime("%A")


def wishMe():
    hour = datetime.datetime.now().hour
    t = time.strftime("%I:%M %p")
    day = cal_day()

    if hour < 12:
        speak(f"Good morning, it's {day} and the time is {t}")
    elif hour < 17:
        speak(f"Good afternoon, it's {day} and the time is {t}")
    else:
        speak(f"Good evening, it's {day} and the time is {t}")


def social_media(query):
    sites = {
        "facebook": "https://www.facebook.com/",
        "whatsapp": "https://web.whatsapp.com/",
        "discord": "https://discord.com/",
        "instagram": "https://www.instagram.com/",
    }
    for name, url in sites.items():
        if has_phrase(query, name):
            speak(f"opening your {name}")
            webbrowser.open(url)
            return
    speak("No result found")


def schedule():
    day = cal_day().lower()
    speak("Boss today's schedule is ")
    week = {
        "monday": "Boss, from 9:00 to 9:50 you have Algorithms class, from 10:00 to 11:50 you have System Design class, from 12:00 to 2:00 you have a break, and today you have Programming Lab from 2:00 onwards.",
        "tuesday": "Boss, from 9:00 to 9:50 you have Web Development class, from 10:00 to 10:50 you have a break, from 11:00 to 12:50 you have Database Systems class, from 1:00 to 2:00 you have a break, and today you have Open Source Projects lab from 2:00 onwards.",
        "wednesday": "Boss, today you have a full day of classes. From 9:00 to 10:50 you have Machine Learning class, from 11:00 to 11:50 you have Operating Systems class, from 12:00 to 12:50 you have Ethics in Technology class, from 1:00 to 2:00 you have a break, and today you have Software Engineering workshop from 2:00 onwards.",
        "thursday": "Boss, today you have a full day of classes. From 9:00 to 10:50 you have Computer Networks class, from 11:00 to 12:50 you have Cloud Computing class, from 1:00 to 2:00 you have a break, and today you have Cybersecurity lab from 2:00 onwards.",
        "friday": "Boss, today you have a full day of classes. From 9:00 to 9:50 you have Artificial Intelligence class, from 10:00 to 10:50 you have Advanced Programming class, from 11:00 to 12:50 you have UI/UX Design class, from 1:00 to 2:00 you have a break, and today you have Capstone Project work from 2:00 onwards.",
        "saturday": "Boss, today you have a more relaxed day. From 9:00 to 11:50 you have team meetings for your Capstone Project, from 12:00 to 12:50 you have Innovation and Entrepreneurship class, from 1:00 to 2:00 you have a break, and today you have extra time to work on personal development and coding practice from 2:00 onwards.",
        "sunday": "Boss, today is a holiday, but keep an eye on upcoming deadlines and use this time to catch up on any reading or project work.",
    }
    if day in week:
        speak(week[day])


# Only these fixed apps can be opened or closed (an allow-list, so a voice command
# can never run an arbitrary program)
APPS = {
    "calculator": ("C:\\Windows\\System32\\calc.exe", "calc.exe"),
    "notepad": ("C:\\Windows\\System32\\notepad.exe", "notepad.exe"),
    "paint": ("C:\\Windows\\System32\\mspaint.exe", "mspaint.exe"),
}


def openApp(query):
    for name, (path, _) in APPS.items():
        if has_phrase(query, name):
            speak(f"opening {name}")
            os.startfile(path)
            time.sleep(2)
            return


def closeApp(query):
    for name, (_, process) in APPS.items():
        if has_phrase(query, name):
            speak(f"closing {name}")
            # Arguments as a list (no shell), so nothing in the query can be run as a command
            subprocess.run(["taskkill", "/f", "/im", process], capture_output=True)
            return


def condition():
    usage = psutil.cpu_percent(interval=1)
    speak(f"CPU is at {usage} percentage")
    battery = psutil.sensors_battery()
    if battery is None:  # desktop computers have no battery
        speak("Boss, this system has no battery, it is running on direct power.")
        return

    percentage = battery.percent
    speak(f"Boss our system have {percentage} percentage battery")
    if percentage >= 80:
        speak("Boss we could have enough charging to continue our recording")
    elif percentage >= 40:
        speak("Boss we should connect our system to charging point to charge our battery")
    else:
        speak("Boss we have very low power, please connect to charging otherwise recording should be off...")


def play_music():
    try:
        if not os.path.isdir(MUSIC_DIR):
            speak("I couldn't find the music folder.")
            return
        songs = [f for f in os.listdir(MUSIC_DIR) if f.lower().endswith(MUSIC_EXTENSIONS)]
        if not songs:
            speak("Oops, I couldn't find any music files.")
            return

        song = os.path.join(MUSIC_DIR, random.choice(songs))
        print(f"Playing: {song}")
        pygame.mixer.init()
        pygame.mixer.music.load(song)
        pygame.mixer.music.play()

        # Keep the program running until the music finishes
        while pygame.mixer.music.get_busy():
            time.sleep(1)
    except Exception as e:
        print(f"Error playing music: {e}")
        speak("Sorry, I couldn't play the music.")


def get_weather():
    if not OPENWEATHER_API_KEY:
        speak("The weather feature is not set up. Please add OPENWEATHER_API_KEY to the .env file.")
        return

    speak("What's the city name?")
    city_name = command()
    if not city_name:
        return

    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": city_name, "appid": OPENWEATHER_API_KEY, "units": "metric"},  # params are URL-encoded safely
            timeout=10,
        )
    except requests.exceptions.RequestException:
        speak("Sorry, I couldn't reach the weather service.")
        return

    if response.status_code == 404:
        speak("City not found")
        return
    if response.status_code != 200:
        speak("Sorry, the weather service returned an error.")
        return

    x = response.json()
    weather_report = (
        f"The temperature in {city_name} is {x['main']['temp']} degrees Celsius, "
        f"humidity is {x['main']['humidity']}%, and the weather is {x['weather'][0]['description']}."
    )
    speak(weather_report)


def ask_wolfram():
    if not WOLFRAM_APP_ID:
        speak("The question feature is not set up. Please add WOLFRAM_APP_ID to the .env file.")
        return

    speak("I can answer to computational and geographical questions. What do you want to ask?")
    question = command()
    if not question:
        return
    try:
        client = wolframalpha.Client(WOLFRAM_APP_ID)
        res = client.query(question)
        answer = next(res.results).text
        speak(answer)
    except Exception:
        speak("I couldn't find an answer.")


def feeling_sad():
    speak("I'm here for you. Want to talk about it or should I play some music to cheer you up?")
    reply = command().lower()
    if has_phrase(reply, "talk", "share", "yes"):
        speak("I'm listening. Tell me what's on your mind.")
        if command():
            speak("Thank you for sharing. Sometimes talking helps. I'm always here for you.")
        else:
            speak("It's okay if you don't feel like talking now. Just know I'm here whenever you need.")
    elif has_phrase(reply, "music", "song", "cheer me up"):
        speak("Sure! Playing something that might lift your mood.")
        play_music()
    else:
        speak("Okay. I'm here whenever you need me.")


# ---------------- Command handling ----------------

def handle_query(query):
    """Run one command. Returns False when Jarvis should shut down."""
    # Order matters: specific phrases are checked before general ones.

    if has_phrase(query, "stop", "exit", "goodbye", "bye", "ok bye", "see you"):
        speak("Your personal AI assistant Jarvis is shutting down, good bye.")
        return False

    elif has_phrase(query, "sad", "not well", "bored", "feeling low", "feeling down", "not feeling good"):
        feeling_sad()

    elif has_phrase(query, "play music", "start a song", "i want to hear music", "play a song",
                    "play something", "play some music", "cheer me up"):
        speak("Sure! Playing something that might lift your mood.")
        play_music()

    elif has_phrase(query, "facebook", "discord", "whatsapp", "instagram"):
        social_media(query)

    elif has_phrase(query, "university time table", "time table", "timetable", "schedule"):
        schedule()

    elif has_phrase(query, "volume up", "increase volume"):
        pyautogui.press("volumeup")
        speak("Volume increased")

    elif has_phrase(query, "volume down", "decrease volume"):
        pyautogui.press("volumedown")
        speak("Volume decreased")

    elif has_phrase(query, "volume mute", "mute the sound", "mute"):
        pyautogui.press("volumemute")
        speak("Volume muted")

    elif has_phrase(query, "open calculator", "open notepad", "open paint"):
        openApp(query)

    elif has_phrase(query, "close calculator", "close notepad", "close paint"):
        closeApp(query)

    elif has_phrase(query, "system condition", "condition of the system"):
        speak("checking the system condition")
        condition()

    elif has_phrase(query, "weather"):
        get_weather()

    elif has_phrase(query, "who made you", "who created you", "who designed you", "who programmed you"):
        speak("I was built by Shantika.")

    elif has_phrase(query, "open stack overflow"):
        webbrowser.open_new_tab("https://stackoverflow.com")
        speak("Stack Overflow is open for you")

    elif has_phrase(query, "news"):
        webbrowser.open_new_tab("https://timesofindia.indiatimes.com/home/headlines")
        speak("Here are some headlines from Times of India. Happy reading!")

    elif has_phrase(query, "search"):
        search_terms = re.sub(r"\bsearch\b( for)?", "", query).strip()
        if search_terms:
            # quote_plus makes the text safe to put in a URL (spaces, &, #, + ...)
            webbrowser.open_new_tab(f"https://www.google.com/search?q={quote_plus(search_terms)}")
            speak(f"Here are the results for {search_terms}")
        else:
            speak("What should I search for?")

    elif has_phrase(query, "open youtube"):
        webbrowser.open_new_tab("https://www.youtube.com")
        speak("YouTube is open for you")

    elif has_phrase(query, "open google"):
        webbrowser.open_new_tab("https://www.google.com")
        speak("Google search is open for you")

    elif has_phrase(query, "open gmail"):
        webbrowser.open_new_tab("https://mail.google.com")
        speak("Gmail is open for you")

    elif has_phrase(query, "can i ask you", "can you answer", "can u answer", "i have a question", "ask a question"):
        ask_wolfram()

    elif has_phrase(query, "what time", "the time", "time is it", "time now"):
        speak(f"The time is {datetime.datetime.now().strftime('%I:%M %p')}")

    elif has_phrase(query, "what day", "today's date", "the date"):
        speak(f"Today is {datetime.datetime.now().strftime('%A, %d %B %Y')}")

    elif has_phrase(query, "good morning"):
        speak("Good morning! I hope you have a productive day ahead.")

    elif has_phrase(query, "good afternoon"):
        speak("Good afternoon! How can I assist you today?")

    elif has_phrase(query, "good evening"):
        speak("Good evening! Hope your day went well.")

    elif has_phrase(query, "who are you", "what is your name", "what's your name", "tell me your name",
                    "what can you do", "who is jarvis"):
        speak("I am Jarvis, your virtual assistant. I can check the weather, search Google, open apps, "
              "tell jokes, and much more.")

    elif has_phrase(query, "how old are you", "what is your age", "your age", "when were you made"):
        speak("I am still sweet sixteen, and I will be that forever.")

    elif has_phrase(query, "joke", "make me laugh"):
        speak("I ate a clock yesterday, it was very time-consuming.")

    elif has_phrase(query, "how are you", "how about you", "are you ok", "how r u", "how's it going", "how are you doing"):
        speak("I'm doing great, thanks for asking! How can I help you?")

    elif has_phrase(query, "you are awesome", "you are great", "you are good"):
        speak("Thank you!")

    elif has_phrase(query, "nice talking", "good talk"):
        speak("It was nice talking to you as well! Come back soon!")

    elif has_phrase(query, "what are you doing", "what are you up to"):
        speak("Talking to you, of course!")

    elif has_phrase(query, "i love you", "do you love me", "do you like me"):
        speak("You are the person who made me and brought me to this wonderful world. Yes, I love you!")

    elif has_phrase(query, "do you have feelings", "can you feel"):
        speak("Of course! I want to feel your emotions and work with humans.")

    elif has_phrase(query, "thank", "thanks", "thank you"):
        speak("Happy to help!")

    elif has_phrase(query, "dumb", "shut up", "idiot"):
        speak("Well that hurts :(")

    else:
        # No rule matched: let the trained intent model handle general conversation.
        # The model is trained on a small dataset, so it can be very confident even about
        # sentences made of words it has never seen. Only trust it when it knows most words.
        response = None
        if known_word_ratio(query) >= 0.5:
            tag, confidence = predict_intent(query)
            if confidence >= INTENT_CONFIDENCE:
                response = intent_response(tag)
        speak(response or "Sorry, I didn't understand that. Could you say it another way?")

    return True


def main():
    pygame.mixer.init()
    wishMe()
    speak("Loading your personal AI assistant Jarvis...")
    speak("how can i help you?")
    while True:
        query = command().lower().strip()
        if not query:
            continue
        if not handle_query(query):
            break


if __name__ == "__main__":
    main()
