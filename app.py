import tensorflow as tf
import pandas as pd
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model



word_index=imdb.get_word_index()
reverse_words={value:key for key,value in word_index.items()}
model=load_model('simple_rnn_imdb.h5')
##helper functions
def decode_review(encoded_review):
    return ' '.join([reverse_words.get(i -3,'?') for i in encoded_review])

import re

VOCAB_SIZE = 1000  # MUST match model

def preprocess_text(text):
    text = re.sub(r'[^\w\s]', '', text)
    words = text.lower().split()
    
    encoded_review = []
    
    for word in words:
        index = word_index.get(word, 2) + 3
        
        # 🔥 KEY FIX: limit vocab
        if index >= VOCAB_SIZE:
            index = 2  # <UNK>
            
        encoded_review.append(index)
    
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    
    return padded_review

def predict_sentiment(review):
    preprocessed_input = preprocess_text(review)   # ✅ use your function
    
    prediction = model.predict(preprocessed_input, verbose=0)
    
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    return sentiment, float(prediction[0][0])



import streamlit as st
st.title('IMDB movie review sentiment analysis')
st.write('Write or Enter a movie to classify the movie is Positive or Negative')
data_input=st.text_area('Movie Review')
if st.button('Classify'):
    preprocesed_input=preprocess_text(data_input)
    prediction=model.predict(preprocesed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    st.write(sentiment)
    st.write(prediction[0][0])

else:
    st.write("Write review")