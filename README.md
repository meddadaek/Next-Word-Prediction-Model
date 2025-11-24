# 🚀 Next Word Prediction Model


👤 Built by
  MEDDAD AEK

If this project helped you, please give it a ⭐ on GitHub — it motivates me to build more cool stuff!



A TensorFlow/Keras project that trains a deep learning model to predict the next word in a sequence, using a text dataset and an Embedding + LSTM architecture.

# 📌 Project Overview

This project trains a neural network to predict the next word based on previous words (1-word context).
It uses:

Text preprocessing

Tokenization

Sequence generation

LSTM-based language model

Categorical cross-entropy training

The dataset used in this notebook is a cleaned text version of Metamorphosis (or any text you provide).

# 🧠 Model Architecture

The model is a Sequential Keras model built with:

Embedding layer — converts integers (token IDs) to dense vectors

LSTM layer — learns sequential dependencies

Dense + ReLU layer — additional nonlinear processing

Output Dense layer (softmax) — outputs probability distribution over vocabulary

# 📂 Project Structure

├── tokenizer1.pkl        # Saved tokenizer
├── metamorphosis_clean.txt  # Input dataset (example)
├── Next_Word_Prediction.ipynb
└── README.md

# 🛠️ How It Works

1️⃣ Load and Clean the Dataset

Reads text file line by line

Removes special characters and punctuation

Deduplicates words

Converts everything into a single cleaned string

2️⃣ Tokenization

Converts each word to an integer

Saves tokenizer for later predictions (tokenizer1.pkl)

3️⃣ Generate Sequences

For each word pair:

[previous_word] → [next_word]


This gives you training input X and labels y.

4️⃣ One-Hot Encode Labels

y is converted using:

to_categorical(y, num_classes=vocab_size)

5️⃣ Train the Model

The model is trained for multiple epochs, with checkpoint saving enabled.

# 🔮 Using the Model for Prediction

After loading tokenizer & model:

def predict_next_word(model, tokenizer, text):
    sequence = tokenizer.texts_to_sequences([text])[0]
    sequence = np.array(sequence[-1:])   # last word only
    prediction = model.predict(sequence)
    predicted_id = np.argmax(prediction)
    return tokenizer.index_word[predicted_id]


Example:

predict_next_word(model, tokenizer, "he turned")

# 📈 Training Notes

You may see a warning for saving .h5 models — this is normal; Keras recommends .keras format.

Training may take time depending on the dataset size.

Accuracy improves with:

larger embeddings

deeper LSTM

more epochs

bigger text corpus

# 🤝 Contributing

Feel free to fork, optimize, and experiment with:

Bigger datasets

Multi-word context windows

GRU or Transformer-based models

Beam search prediction

# ✔️ Requirements

tensorflow
keras
numpy
pickle


Install using:

pip install tensorflow numpy
