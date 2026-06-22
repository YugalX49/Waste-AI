"""
MySQL database configuration and initialization.
Creates the predictions table if it doesn't exist.
"""
import mysql.connector

DB_CONFIG = {
    "host": "localhost",
    "user": "root",        # Change to your MySQL username
    "password": "",        # Change to your MySQL password
    "database": "waste_db"
}

def get_connection():
    return mysql.connector.connect(**DB_CONFIG)

def init_db():
    """Create database and table if they don't exist."""
    # Connect without specifying DB to create it if needed
    conn = mysql.connector.connect(
        host=DB_CONFIG["host"],
        user=DB_CONFIG["user"],
        password=DB_CONFIG["password"]
    )
    cursor = conn.cursor()
    cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']}")
    cursor.execute(f"USE {DB_CONFIG['database']}")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            filename VARCHAR(255) NOT NULL,
            predicted_label VARCHAR(100) NOT NULL,
            confidence FLOAT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    cursor.close()
    conn.close()
