import re
import string
import nltk   #natural language processing
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))    #putting the english stopwords in a set

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)                 # HTML tags بيبدل اي باترن بمسافة
    text = re.sub(r'http\S+|www\S+', ' ', text)        # URLs
    text = re.sub(r'\d+', ' ', text)                   # numbers     \d+ means 1 number or more
    text = text.translate(str.maketrans('', '', string.punctuation))   #remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()    #strip removes from start and end
    words = [w for w in text.split() if w not in stop_words]      #split string to list of words
    return ' '.join(words)    #join words to form a string