import sys
import pickle
import numpy as np

# Comprehensive numpy compatibility fix for old pickle files
if 'numpy._core' not in sys.modules:
    import types
    numpy_core = types.ModuleType('numpy._core')
    numpy_core.multiarray = np
    sys.modules['numpy._core'] = numpy_core
    sys.modules['numpy._core.multiarray'] = np

# Fix for numpy._reconstruct
if not hasattr(np, '_reconstruct'):
    np._reconstruct = np.core.multiarray._reconstruct

import streamlit as st
import torch
import torch.nn.functional as F
import re
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from groq import Groq
from dotenv import load_dotenv
import os



# ========== Setup ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

nltk.download('stopwords')
nltk.download('wordnet')
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()



import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]  # Streamlit Cloud
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")   # Local .env

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing. Please add it to Streamlit Secrets or your .env file.")
    st.stop()
client = Groq(api_key=GROQ_API_KEY)

# Initialize session state for chat input
if "chat_input_value" not in st.session_state:
    st.session_state.chat_input_value = ""
if "symptoms" not in st.session_state:
    st.session_state.symptoms = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []



# ========== Tokenizer ==========
class SimpleTokenizer:
    def __init__(self, texts):
        tokens = set()
        for text in texts:
            tokens.update(text.split())
        self.word2idx = {word: idx + 2 for idx, word in enumerate(sorted(tokens))}
        self.word2idx["<PAD>"] = 0
        self.word2idx["<UNK>"] = 1
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}

    def encode(self, text, max_len=30):
        tokens = text.split()
        ids = [self.word2idx.get(t, 1) for t in tokens][:max_len]
        ids += [0] * (max_len - len(ids))
        return ids

# ========== Load Tokenizer & Label Encoder ==========
with open("tokenizer (1).pkl", "rb") as f:
    tokenizer = pickle.load(f, encoding='latin1')

with open("label_encoder (1).pkl", "rb") as f:
    label_encoder = pickle.load(f, encoding='latin1')

# ========== Model ==========
class TransformerClassifier(torch.nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, ff_dim, num_classes, max_len):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = torch.nn.Parameter(torch.randn(1, max_len, embed_dim))
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim)
        self.transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = torch.nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        embed = self.embedding(x) + self.pos_embedding[:, :x.size(1), :]
        transformed = self.transformer(embed)
        pooled = transformed.mean(dim=1)
        return self.fc(pooled)

# ========== Load Trained Model ==========
model = TransformerClassifier(
    vocab_size=len(tokenizer.word2idx),
    embed_dim=64,
    num_heads=4,
    ff_dim=128,
    num_classes=len(label_encoder.classes_),
    max_len=30
).to(device)

model.load_state_dict(
    torch.load("disease3_model.pt", map_location=device)
)
model.eval()

# ========== Helper Functions ==========
def get_synonyms(word):
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonym = lemma.name().replace("_", " ")
            if synonym != word:
                synonyms.add(synonym)
    return list(synonyms)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s,]", "", text)
    words = text.split()
    filtered = []
    for word in words:
        if word not in stop_words:
            lemma = lemmatizer.lemmatize(word)
            filtered.append(lemma)
            synonyms = get_synonyms(lemma)
            filtered.extend(synonyms[:1])  # Just 1 synonym for simplicity
    return " ".join(filtered)

def predict_disease(symptom_input):
    cleaned = clean_text(symptom_input)
    encoded = tokenizer.encode(cleaned)
    input_tensor = torch.tensor([encoded], dtype=torch.long).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1).cpu().numpy()[0]
        top3_idx = np.argsort(probs)[-3:][::-1]
        top3_labels = label_encoder.inverse_transform(top3_idx)
        top3_scores = probs[top3_idx]

    return [(label, float(score)) for label, score in zip(top3_labels, top3_scores)]

# ========== Groq Chatbot Function ==========
def generate_bot_response(user_message):
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a helpful healthcare assistant. Only respond to medical or health-related questions. If a question is unrelated, politely refuse."},
                {"role": "user", "content": user_message},
            ],
            model="llama-3.1-8b-instant"

        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Sorry, I couldn't process your request. ({str(e)})"

# ========== Streamlit UI ==========
st.set_page_config(page_title="Smart Heal", page_icon="🩺", layout="wide")

# Custom CSS for better styling
st.markdown("""
<style>
    .main {
        padding-top: 2rem;
    }
    .chat-container {
        display: flex;
        flex-direction: column;
        height: 1px;
        border: 3px solid #007AFF;
        border-radius: 15px;
        padding: 1.5rem;
        background: linear-gradient(180deg, #ffffff 0%, #f8f9fa 100%);
        overflow-y: auto;
        margin-bottom: 1rem;
    }
    .chat-container::-webkit-scrollbar {
        width: 8px;
    }
    .chat-container::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 10px;
    }
    .chat-container::-webkit-scrollbar-thumb {
        background: #007AFF;
        border-radius: 10px;
    }
    .chat-container::-webkit-scrollbar-thumb:hover {
        background: #0051CC;
    }
    .user-message {
        display: flex;
        justify-content: flex-end;
        margin-bottom: 1.2rem;
    }
    .user-message-bubble {
        background: linear-gradient(135deg, #007AFF 0%, #0051CC 100%);
        color: white;
        padding: 1rem 1.4rem;
        border-radius: 20px;
        max-width: 75%;
        word-wrap: break-word;
        font-size: 0.95rem;
        box-shadow: 0 2px 5px rgba(0, 122, 255, 0.3);
    }
    .bot-message {
        display: flex;
        justify-content: flex-start;
        margin-bottom: 1.2rem;
    }
    .bot-message-bubble {
        background: white;
        color: #333;
        padding: 1rem 1.4rem;
        border-radius: 20px;
        max-width: 75%;
        word-wrap: break-word;
        font-size: 0.95rem;
        border: 2px solid #E8E8E8;
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);
    }
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .chat-input-section {
        border-top: 2px solid #E8E8E8;
        padding-top: 1rem;
        margin-top: 1rem;
    }
    .empty-chat {
        display: flex;
        align-items: center;
        justify-content: center;
        height: 400px;
        text-align: center;
        color: #999;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

st.title("🩺 Smart Heal")
st.markdown("Your AI-Powered Healthcare Assistant")

# Create two columns for better layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Disease Prediction")
    st.markdown("Enter your symptoms and get predictions")
    
    # Input field
    user_input = st.text_area("Describe your symptoms:", value=st.session_state.get("symptoms", ""), key="symptoms", height=100)
    
    # Buttons
    col_btn1, col_btn2 = st.columns(2)
    
    with col_btn1:
        if st.button("🔍 Predict Disease", use_container_width=True):
            if user_input.strip():
                predictions = predict_disease(user_input)
                st.markdown("### Top 3 Predictions:")
                for idx, (label, confidence) in enumerate(predictions, 1):
                    progress_value = confidence
                    st.markdown(f"""
                    <div class="prediction-card">
                        <strong>{idx}. {label}</strong>
                        <div style="margin-top: 0.5rem;">Confidence: <strong>{confidence:.1%}</strong></div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning("⚠️ Please enter some symptoms.")
    
    with col_btn2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.symptoms = ""
            st.rerun()

with col2:
    st.subheader("💬 Chat with Assistant")
    st.markdown("Ask health-related questions")
    
    # Chat display container
    chat_container = st.container()
    
    with chat_container:
        if st.session_state.chat_history:
            st.markdown("""
            <div class="chat-container">
            """, unsafe_allow_html=True)
            
            # Display chat history with better styling
            chat_display = st.empty()
            
            chat_html = ""
            for sender, message in st.session_state.chat_history:
                if sender == "You":
                    chat_html += f"""
                    <div class="user-message">
                        <div class="user-message-bubble">
                            🧑 {message}
                        </div>
                    </div>
                    """
                else:
                    chat_html += f"""
                    🤖 {message}
                    
                    """
            
            chat_display.markdown(chat_html, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("💡 Start a conversation! Ask any health-related questions.")
    
    # Chat input
    st.markdown("---")
    user_query = st.text_input("Type your question:", key="chat_input", placeholder="Ask me something about health...")
    
    col_send, col_clear = st.columns([4, 1])
    
    with col_send:
        if st.button("📤 Send", use_container_width=True):
            if user_query.strip():
                st.session_state.chat_history.append(("You", user_query))
                with st.spinner("🤔 Thinking..."):
                    response = generate_bot_response(user_query)
                st.session_state.chat_history.append(("Smart Heal", response))
                st.rerun()
            else:
                st.warning("Please enter a message.")
    
    with col_clear:
        if st.button("🗑️", use_container_width=True, help="Clear chat history"):
            st.session_state.chat_history = []
            st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9rem;">
    <p>💚 Smart Heal - Your Personal Healthcare Assistant</p>
    <p style="font-size: 0.8rem;">⚠️ Disclaimer: This tool provides suggestions only and should not replace professional medical advice. Always consult a doctor.</p>
</div>
""", unsafe_allow_html=True)
