import pickle



model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')

ps = PorterStemmer()

def clean_text(text):
    text = text.lower()
    text = re.sub('[^a-z]', ' ', text)
    words = text.split()
    words = [ps.stem(w) for w in words if w not in stopwords.words('english')]
    return ' '.join(words)



email = "Congratulations! You won a free prize"
clean = clean_text(email)
vector = vectorizer.transform([clean])

prediction = model.predict(vector)

print("Spam" if prediction[0] == 1 else "Not Spam")