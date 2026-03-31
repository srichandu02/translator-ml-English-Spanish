from flask import Flask, render_template, request

print("Starting Machine Translation Project...\n")

# Import Libraries
import pandas as pd
import numpy as np
import string
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

app = Flask(__name__)

# DATASET
data = [
("Hello", "Hola"),
("Hello, how are you?", "Hola, ¿cómo estás?"),
("Good morning", "Buenos días"),
("Good afternoon", "Buenas tardes"),
("Good evening", "Buenas noches"),
("Good night", "Buenas noches"),
("How are you?", "¿Cómo estás?"),
("Thank you", "Gracias"),
("Thanks a lot", "Muchas gracias"),
("Please", "Por favor"),
("Sorry", "Lo siento"),
("Excuse me", "Perdón"),
("Nice to meet you", "Mucho gusto"),
("What is your name?", "¿Cómo te llamas?"),
("My name is John", "Me llamo John"),
("Where are you from?", "¿De dónde eres?"),
("I am from India", "Soy de India"),
("I am a student", "Soy estudiante"),
("I am hungry", "Tengo hambre"),
("I am tired", "Estoy cansado"),
("I am learning AI", "Estoy aprendiendo IA"),
("I love programming", "Me gusta programar"),
("I love Python", "Me encanta Python"),
("Do you speak English?", "¿Hablas inglés?"),
("Where is the airport?", "¿Dónde está el aeropuerto?"),
("Where is the bus stop?", "¿Dónde está la parada de autobús?"),
("Where is the hotel?", "¿Dónde está el hotel?"),
("How much is this?", "¿Cuánto cuesta esto?"),
("What time is it?", "¿Qué hora es?"),
("Can you help me?", "¿Puedes ayudarme?"),
("Open the door", "Abre la puerta"),
("Close the window", "Cierra la ventana"),
("Turn on the light", "Enciende la luz"),
("Turn off the light", "Apaga la luz"),
("I like music", "Me gusta la música"),
("I like movies", "Me gustan las películas"),
("I am going to college", "Voy a la universidad"),
("I am studying machine learning", "Estoy estudiando aprendizaje automático"),
("Today is a good day", "Hoy es un buen día"),
("See you later", "Nos vemos luego"),
("Take care", "Cuídate"),
("Good luck", "Buena suerte"),
("Welcome", "Bienvenido"),
("Congratulations", "Felicidades"),
("I love you", "Te amo")
]

df = pd.DataFrame(data, columns=["English", "Spanish"])

# PREPROCESSING
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    return " ".join(tokens)

df["English_clean"] = df["English"].apply(preprocess)

# TRAIN MODEL
print("Training model...")

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["English_clean"])
X_all = vectorizer.transform(df["English_clean"])

print("Model training completed!")

# TRANSLATE FUNCTION
def translate(sentence):
    cleaned = preprocess(sentence)
    vec = vectorizer.transform([cleaned])

    similarities = cosine_similarity(vec, X_all).flatten()
    idx = np.argmax(similarities)

    if similarities[idx] > 0.2:
        return df.iloc[idx]["Spanish"]
    else:
        return "Translation not found"

# WEB ROUTE
@app.route("/", methods=["GET", "POST"])
def home():
    translation = ""
    if request.method == "POST":
        text = request.form["text"]
        translation = translate(text)

    return render_template("index.html", translation=translation)

if __name__ == "__main__":
    app.run(debug=True)