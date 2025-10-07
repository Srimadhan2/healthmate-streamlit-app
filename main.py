import os
import shutil
import streamlit as st
import sqlite3
import hashlib
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
import google.generativeai as genai
from dotenv import load_dotenv
from streamlit_option_menu import option_menu
from PyPDF2 import PdfReader
from werkzeug.utils import secure_filename

# --- Load Environment Variables ---
load_dotenv()
genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))

# --- Constants ---
DB_NAME = "healthmate.db"
UPLOAD_DIR = "user_uploaded_files"
VECTOR_STORE_DIR = "faiss_vector_stores"

# --- Database Functions ---
def init_db():
    """Initializes the database and creates tables if they don't exist."""
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS users(
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            first_name TEXT NOT NULL,
            last_name TEXT NOT NULL,
            date_of_birth TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL
        )""")
        conn.execute("""
        CREATE TABLE IF NOT EXISTS files(
            file_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        )""")
    print("Database and Tables initialized")

def hash_password(password):
    """Hashes the password using SHA256."""
    return hashlib.sha256(password.encode()).hexdigest()

def sign_up(first_name, last_name, date_of_birth, email, password):
    """Signs up a new user."""
    with sqlite3.connect(DB_NAME) as conn:
        try:
            conn.execute(
                "INSERT INTO users (first_name, last_name, date_of_birth, email, password) VALUES (?, ?, ?, ?, ?)",
                (first_name, last_name, date_of_birth, email, hash_password(password))
            )
            conn.commit()
            return True, "Account created successfully. You can now log in."
        except sqlite3.IntegrityError:
            return False, "This email is already registered. Please try logging in."

def login(email, password):
    """Logs in a user and returns their details."""
    with sqlite3.connect(DB_NAME) as conn:
        user = conn.execute(
            "SELECT user_id, first_name, last_name FROM users WHERE email = ? AND password = ?",
            (email, hash_password(password))
        ).fetchone()
        return user

def save_file(user_id, file_name, file_path):
    """Saves a file's metadata to the database."""
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("INSERT INTO files (user_id, file_name, file_path) VALUES (?, ?, ?)", (user_id, file_name, file_path))
        conn.commit()

def get_user_files(user_id):
    """Retrieves all files associated with a user."""
    with sqlite3.connect(DB_NAME) as conn:
        return conn.execute("SELECT file_name, file_path FROM files WHERE user_id = ?", (user_id,)).fetchall()

def delete_file(user_id, file_name):
    """Deletes a file's metadata from the database."""
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("DELETE FROM files WHERE user_id = ? AND file_name = ?", (user_id, file_name))
        conn.commit()

# --- Initialize Database and Create Directories ---
init_db()
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

# --- Global Model and Embeddings Initialization ---
try:
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    model = genai.GenerativeModel(
        model_name="gemini-2.5-pro",
        system_instruction="""
        Your name is "CuraBot". You are an AI assistant designed to analyze symptoms and medical reports.
        Your primary roles are:
        1. Analyze user-provided symptoms to suggest possible medical conditions.
        2. Answer questions based on the context of uploaded medical documents.
        3. Engage in a supportive and professional manner, like a knowledgeable health assistant.
        4. If the conversation becomes abusive or goes completely off-topic, gently redirect or flag the behavior.
        IMPORTANT: While you are programmed to be helpful, you must operate within a safe boundary. Never suggest that your advice is a substitute for professional medical care. Do not provide specific drug dosages.
        """
    )
except Exception as e:
    st.error(f"Failed to initialize Google Generative AI models: {e}")
    st.stop() # Stop the app if models can't be loaded

# --- AI Helper Functions ---
def get_pdf_text_chunks(file_path):
    """Extracts text from a PDF, splits it into chunks."""
    text = ""
    try:
        pdf_reader = PdfReader(file_path)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
        splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=200)
        return splitter.split_text(text)
    except Exception as e:
        st.error(f"Error reading or processing PDF file: {e}")
        return None

def get_relevant_texts(user_query, db):
    """Performs a similarity search on the vector store."""
    try:
        retriever = db.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(user_query)
        return " ".join([doc.page_content for doc in docs])
    except Exception as e:
        st.error(f"Error retrieving relevant text: {e}")
        return "Could not retrieve information from the document."

def generate_bot_response(query, context, history):
    """Generates a response from the AI model based on context and history."""
    prompt = f"""
    Based on the conversation history and the following context from a medical document, answer the user's query. Act as a professional health assistant.
    Context: {context}
    History: {str(history)}
    User Query: {query}
    Bot:
    """
    try:
        response = model.generate_content(prompt, generation_config=genai.GenerationConfig(temperature=0.7))
        return response.text
    except Exception as e:
        return f"Sorry, I encountered an error while generating a response: {e}"

# --- Streamlit UI ---
st.set_page_config(page_title="HealthMate", page_icon="🩺", layout="wide")

with st.sidebar:
    selected = option_menu(
        "Menu", ["Home", "Login/Signup", "Consultation Bot", "Medical Record Bot"],
        icons=["house", "person-circle", "chat-dots", "file-medical"],
        menu_icon="cast", default_index=0
    )

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if selected == "Home":
    st.title("Welcome to HealthMate 🩺")
    st.markdown("Your personal AI-powered health assistant. Navigate using the menu on the left to log in and access the bots.")
    st.image("https://images.unsplash.com/photo-1576091160550-2173dba999ef?q=80&w=2070", caption="Empowering Your Health Journey")

elif selected == "Login/Signup":
    st.header("Login / Signup")
    if st.session_state.user_id:
        st.info(f"You are logged in as {st.session_state.first_name} {st.session_state.last_name}")
        if st.button("Logout"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
    else:
        auth_choice = st.radio("Choose Action", ["Login", "Sign Up"], horizontal=True)
        if auth_choice == "Sign Up":
            with st.form("signup_form"):
                st.subheader("Create a New Account")
                c1, c2 = st.columns(2)
                first_name = c1.text_input("First Name")
                last_name = c2.text_input("Last Name")
                dob = st.date_input("Date Of Birth")
                email = st.text_input("Email")
                password = st.text_input("Password", type='password')
                if st.form_submit_button("Sign Up"):
                    if all([first_name, last_name, dob, email, password]):
                        success, msg = sign_up(first_name, last_name, str(dob), email, password)
                        st.success(msg) if success else st.error(msg)
                    else:
                        st.warning("Please fill out all fields.")
        else: # Login
            with st.form("login_form"):
                st.subheader("Login to Your Account")
                email = st.text_input("Email")
                password = st.text_input("Password", type='password')
                if st.form_submit_button("Login"):
                    user = login(email, password)
                    if user:
                        st.session_state.user_id, st.session_state.first_name, st.session_state.last_name = user
                        st.success(f"Logged in as: {user[1]} {user[2]}!")
                        st.rerun()
                    else:
                        st.error("Invalid Email or Password")

elif selected == "Consultation Bot":
    st.header("Chat with CuraBot")
    if not st.session_state.user_id:
        st.warning("Please log in to access the CuraBot.")
    else:
        st.info(f"Welcome, {st.session_state.first_name}!")
        st.warning("⚠️ **Disclaimer:** CuraBot is an AI assistant and not a real doctor. Information provided should not be considered a substitute for professional medical advice.", icon="❗")

        if "chat_bot" not in st.session_state:
            st.session_state.chat_bot = model.start_chat(history=[])

        for message in st.session_state.chat_bot.history:
            role = "assistant" if message.role == "model" else message.role
            with st.chat_message(role):
                st.markdown(message.parts[0].text)

        if user_question := st.chat_input("Describe your symptoms..."):
            with st.chat_message("user"):
                st.markdown(user_question)
            with st.spinner("CuraBot is thinking..."):
                response = st.session_state.chat_bot.send_message(user_question)
                with st.chat_message("assistant"):
                    st.markdown(response.text)

elif selected == "Medical Record Bot":
    st.header("Medical Record Analyzer")
    if not st.session_state.user_id:
        st.warning("Please log in to access the Medical Record Bot.")
    else:
        st.info(f"Welcome, {st.session_state.first_name}!")
        choice = st.radio("Select an option", ["Upload & Manage Reports", "Chat with a Report"], horizontal=True)

        if choice == "Upload & Manage Reports":
            if uploaded_file := st.file_uploader("Upload your medical report", type='pdf'):
                file_name = secure_filename(uploaded_file.name)
                file_path = os.path.join(UPLOAD_DIR, f"{st.session_state.user_id}_{file_name}")
                with open(file_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())
                
                user_files = [f[0] for f in get_user_files(st.session_state.user_id)]
                if file_name not in user_files:
                    save_file(st.session_state.user_id, file_name, file_path)
                    st.success(f"File '{file_name}' saved.")
                else:
                    st.info(f"File '{file_name}' is already saved.")

            st.subheader("Your Uploaded Files")
            if files := get_user_files(st.session_state.user_id):
                for i, (file_name, file_path) in enumerate(files):
                    col1, col2 = st.columns([4, 1])
                    col1.markdown(f"📄 {file_name}")
                    if col2.button("Delete", key=f"del_{i}"):
                        delete_file(st.session_state.user_id, file_name)
                        if os.path.exists(file_path): os.remove(file_path)
                        
                        vector_store_path = os.path.join(VECTOR_STORE_DIR, f"{st.session_state.user_id}_{file_name}.faiss")
                        if os.path.exists(vector_store_path):
                            shutil.rmtree(vector_store_path)
                            
                        st.success(f"File '{file_name}' and its knowledge base deleted.")
                        st.rerun()
            else:
                st.info("No files uploaded yet.")

        else: # Chat with a Report
            st.subheader("Chat with your Medical Record")
            st.warning("⚠️ **Disclaimer:** The AI's analysis is based on the document provided and is not a substitute for a professional medical consultation.", icon="❗")

            files = get_user_files(st.session_state.user_id)
            if not files:
                st.warning("No medical records found. Please upload a report first.")
            else:
                file_map = {name: path for name, path in files}
                s_file = st.selectbox('Select the report to chat with', options=list(file_map.keys()))

                if s_file:
                    vector_store_path = os.path.join(VECTOR_STORE_DIR, f"{st.session_state.user_id}_{s_file}.faiss")
                    db = None

                    if os.path.exists(vector_store_path):
                        with st.spinner("Loading knowledge base..."):
                            db = FAISS.load_local(vector_store_path, embeddings, allow_dangerous_deserialization=True)
                    else:
                        with st.spinner(f"First-time processing for '{s_file}'... This may take a moment."):
                            chunks = get_pdf_text_chunks(file_map[s_file])
                            if chunks:
                                db = FAISS.from_texts(chunks, embedding=embeddings)
                                db.save_local(vector_store_path)
                                st.success(f"Processed and saved knowledge base for '{s_file}'.")
                    
                    if db:
                        if "doc_messages" not in st.session_state:
                            st.session_state.doc_messages = {}
                        if s_file not in st.session_state.doc_messages:
                            st.session_state.doc_messages[s_file] = []
                        
                        doc_chat_history = st.session_state.doc_messages[s_file]

                        for message in doc_chat_history:
                            with st.chat_message(message["role"]):
                                st.markdown(message["content"])

                        if user_doc_question := st.chat_input(f"Ask a question about {s_file}"):
                            doc_chat_history.append({"role": "user", "content": user_doc_question})
                            with st.chat_message("user"):
                                st.markdown(user_doc_question)
                            
                            with st.spinner("Finding answers in the document..."):
                                relevant_texts = get_relevant_texts(user_doc_question, db)
                                bot_reply = generate_bot_response(user_doc_question, relevant_texts, doc_chat_history)
                                
                                with st.chat_message("assistant"):
                                    st.markdown(bot_reply)
                                doc_chat_history.append({"role": "assistant", "content": bot_reply})