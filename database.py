import sqlite3
import hashlib
from datetime import datetime
import pandas as pd

DB_NAME = "plant_health.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            email TEXT,
            phone TEXT,
            created_at TEXT
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            disease TEXT,
            confidence REAL,
            severity TEXT,
            timestamp TEXT,
            image_blob BLOB,
            FOREIGN KEY(username) REFERENCES users(username)
        )
    ''')
    conn.commit()
    conn.close()

def make_hash(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def check_user(username, password):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('SELECT password_hash FROM users WHERE username = ?', (username,))
    data = c.fetchone()
    conn.close()
    if data:
        return data[0] == make_hash(password)
    return False

def add_user(username, password, email="", phone=""):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('SELECT username FROM users WHERE username = ?', (username,))
    if c.fetchone():
        conn.close()
        return False
    
    c.execute('''
        INSERT INTO users (username, password_hash, email, phone, created_at) 
        VALUES (?, ?, ?, ?, ?)
    ''', (username, make_hash(password), email, phone, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()
    return True

def get_user_profile(username):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('SELECT email, phone FROM users WHERE username = ?', (username,))
    data = c.fetchone()
    conn.close()
    return data if data else ("", "")

def update_user_profile(username, email, phone):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('UPDATE users SET email = ?, phone = ? WHERE username = ?', (email, phone, username))
    conn.commit()
    conn.close()

def save_prediction(username, disease, confidence, severity, image_bytes):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute('''
        INSERT INTO history (username, disease, confidence, severity, timestamp, image_blob)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (username, disease, confidence, severity, timestamp, image_bytes))
    conn.commit()
    conn.close()

def get_user_history(username):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    # UPDATED: Now selects 'id' as the first column
    c.execute('''
        SELECT id, disease, confidence, severity, timestamp, image_blob 
        FROM history WHERE username = ? ORDER BY id DESC
    ''', (username,))
    data = c.fetchall()
    conn.close()
    return data

def get_history_dataframe(username):
    conn = sqlite3.connect(DB_NAME)
    query = '''
        SELECT timestamp, disease, confidence, severity 
        FROM history WHERE username = ? ORDER BY id DESC
    '''
    df = pd.read_sql_query(query, conn, params=(username,))
    conn.close()
    return df