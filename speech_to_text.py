import speech_recognition as sr
import time
import threading
import sys
import json
import re
import numpy as np
from datetime import datetime
from transformers import pipeline
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os

recording = False  # Global variable
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Load NLP models
embedding_model = SentenceTransformer('all-mpnet-base-v2')
language_model = pipeline("text2text-generation", model="google/flan-t5-small", device_map="auto")

def is_question(text):
   text = text.lower().strip()
   question_starters = (
       "who", "what", "when", "where", "why", "how", "do", "does", "is", "are", "can",
       "could", "should", "would", "will", "shall", "was", "were", "did", "has", "have",
       "had", "am", "may", "might", "must"
   )

   if text.split()[0] in question_starters:
       return True

   question_patterns = [
       r"tell me about (.+)",
       r"explain (.+)",
       r"what is (.+)",
       r"how does (.+)",
       r"can you describe (.+)",
       r"give me information on (.+)"
   ]

   for pattern in question_patterns:
       if re.match(pattern, text):
           return True
   return False

def get_storage_filename():
    """Generates a filename based on the current 3-month period."""
    now = datetime.now()
    quarter = (now.month - 1) // 3 + 1
    return f"conversation_Q{quarter}_{now.year}.txt"

def archive_old_data():
    """Moves old data to an archive file when starting a new 3-month period."""
    storage_file = get_storage_filename()
    archive_folder = "conversation_archive"
    os.makedirs(archive_folder, exist_ok=True)
    
    for file in os.listdir():
        if file.startswith("conversation_Q") and file != storage_file:
            os.rename(file, os.path.join(archive_folder, file))
            print(f"Archived {file} to {archive_folder}/")

def recognize_speech():
    global recording
    r = sr.Recognizer()
    with sr.Microphone() as source:
        r.adjust_for_ambient_noise(source) 
        print("Listening... Say 'exit' to stop.")
        while recording:
            try:
                audio = r.listen(source, timeout=15, phrase_time_limit=15)
                text = r.recognize_google(audio).strip()
                if text.lower() == "exit":
                    recording = False
                    print("Stopping recording...")
                    break
                
                print(f"You said: {text}")
                save_to_file(text)

                if is_question(text):
                    answer = get_answer(text)
                    print(f"Answer: {answer}")

            except sr.UnknownValueError:
                print("Could not understand audio.")
            except sr.RequestError as e:
                print(f"Could not request results; {e}")
            except sr.WaitTimeoutError:
                print("No speech detected.")
            except Exception as e:
                print(f"An unexpected error occurred: {e}")

def save_to_file(text):
    """Saves transcribed text to the current conversation file."""
    filename = get_storage_filename()
    with open(filename, "a") as f:
        f.write(text + "\n")

def create_embeddings(chunks):
   return [embedding_model.encode(chunk).tolist() for chunk in chunks]

# Read past conversation history
def read_conversation(filename="recorded_conversation.txt"):
   try:
       with open(filename, "r") as f:
           return f.read()
   except FileNotFoundError:
       return ""
   
# Chunk text into smaller parts for processing
def chunk_text(text, chunk_size=100):
   return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

def process_and_save():
    """Processes and saves conversation embeddings for the current period."""
    filename = get_storage_filename()
    output_file = filename.replace(".txt", "_data.json")
    
    conversation_text = read_conversation(filename)
    if not conversation_text:
        return
    
    chunks = chunk_text(conversation_text)
    embeddings = create_embeddings(chunks)
    
    data = {"chunks": [{"text": chunk, "embedding": embedding} for chunk, embedding in zip(chunks, embeddings)]}
    
    with open(output_file, "w") as f:
        json.dump(data, f, indent=4)
    
    print(f"Processed conversation data saved to {output_file}")

def get_answer(question):
    """Retrieves an answer from the most recent conversation data."""
    filename = get_storage_filename().replace(".txt", "_data.json")
    conversation_data = load_conversation_data(filename)
    if conversation_data is None:
        return "No conversation data available. Please run the recording script first."

    question_embedding = create_question_embedding(question)
    most_similar_chunk, similarity = find_most_similar_chunk(question_embedding, conversation_data)
    
    if most_similar_chunk:
        prompt = f"Context: {most_similar_chunk}\nQuestion: {question}\n\nAnswer:\n"
        try:
            answer = language_model(prompt, max_length=200)[0]['generated_text']
            return answer
        except Exception as e:
            return f"Error generating answer: {e}"
    else:
        return "I don't have enough information to answer that."

def find_most_similar_chunk(question_embedding, conversation_data, threshold=0.3):
   best_similarity = -1
   most_similar_chunk = None


   for chunk_data in conversation_data["chunks"]:
       chunk_embedding = np.array(chunk_data["embedding"]).reshape(1, -1)
       question_embedding_np = np.array(question_embedding).reshape(1, -1)
       similarity = cosine_similarity(question_embedding_np, chunk_embedding)[0][0]


       if similarity > best_similarity and similarity >= threshold:
           best_similarity = similarity
           most_similar_chunk = chunk_data["text"]


   return most_similar_chunk, best_similarity

def create_question_embedding(question):
   return embedding_model.encode(question).tolist()

def check_for_exit():
   global recording
   while True:
       user_input = sys.stdin.readline().strip()
       if user_input.lower() == "exit":
           recording = False
           print("Stopping recording...")
           break
       time.sleep(0.1)

# Load past conversation data
def load_conversation_data(filename="conversation_data.json"):
   try:
       with open(filename, "r") as f:
           return json.load(f)
   except FileNotFoundError:
       print(f"Error: File '{filename}' not found.")
       return None
   
if __name__ == "__main__":
    archive_old_data()
    start_recording = input("Do you want to start recording? (yes/no): ")
    
    if start_recording.lower() == "yes":
        recording = True
        print("Recording started. Say 'exit' to stop.")
        exit_thread = threading.Thread(target=check_for_exit)
        exit_thread.daemon = True
        exit_thread.start()
        try:
            recognize_speech()
        except KeyboardInterrupt:
            print("\nKeyboardInterrupt detected. Stopping recording...")
            recording = False
        print("Recording stopped. Conversation saved.")
        process_and_save()
    else:
        print("Recording not started.")
