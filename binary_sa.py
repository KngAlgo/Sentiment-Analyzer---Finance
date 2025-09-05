import tensorflow as tf
import numpy as np
import pandas as pd

from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from keras import Sequential
from keras.layers import Embedding, Dense, LSTM
from keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split

class SentimentAnalyzer:
    def __init__(self, vocab_size=10000, seq_length=53, embed_shape=128):
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.shape = embed_shape
        self.tokenizer = None  

        # seq length should be 53
        # vocab size

    def preprocess_data(self, text, labels=None):
        # Step 1: Create tokenizer only if it doesn't exist (avoid recreating)
        if self.tokenizer is None:
            self.tokenizer = Tokenizer(num_words=self.vocab_size, oov_token="<OOV>")
            self.tokenizer.fit_on_texts(text)  # Only fit during first call (training)
        
        # Step 2: Convert texts to sequences of numbers
        seqs = self.tokenizer.texts_to_sequences(text)
        
        # Step 3: Pad sequences to make them uniform length (fix: maxlen not max_len)
        padded_seqs = pad_sequences(seqs, maxlen=self.seq_length, padding='post')
        
        # Step 4: Handle labels and return processed data
        if labels is not None:
            return padded_seqs, np.array(labels)  # Return both data and labels
        else:
            return padded_seqs  # Return only data (for prediction)

    def process_data(self, data, labels):

        processed_data, processed_labels = self.preprocess_data(data, labels)
        x_train, x_test, y_train, y_test = train_test_split(processed_data, processed_labels, test_size=0.25, random_state=42)

        return x_train, x_test, y_train, y_test
    
    def build_model(self):
        self.model = Sequential([
            Embedding(self.vocab_size, self.shape, input_length=self.seq_length),
            LSTM(32, dropout=0.3, return_sequences=True),
            LSTM(64, dropout=0.3, return_sequences=True),  
            LSTM(128, dropout=0.5),
            Dense(1, activation='sigmoid', dtype='float32')  # Force float32 for mixed precision
        ])

        self.model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

        return self.model

    def train(self, data, labels):

        x_train, x_test, y_train, y_test = self.process_data(data, labels)

        self.build_model()  # This stores model in self.model

        checkpoint = ModelCheckpoint("binary_sa.h5", save_best_only=True, monitor="val_loss")

        history = self.model.fit(x_train, y_train, epochs=10, batch_size=128, validation_data=(x_test, y_test), callbacks=[checkpoint])

        return history  # Return the stored model

text = pd.read_csv("data.csv")

# Fix: Binary classification - remove neutral, keep only positive/negative
mask = text['Sentiment'].isin(['positive', 'negative'])  # Filter out neutral
text = text[mask]

labels = text['Sentiment'].map({'negative': 0, 'positive': 1})  # Only 2 classes
data = text['Sentence'].tolist()

classifier = SentimentAnalyzer()

history = classifier.train(data, labels)

