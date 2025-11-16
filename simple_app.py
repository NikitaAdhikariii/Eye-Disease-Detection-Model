"""
Simplified Eye Disease Detection System
Main Flask Application - Simplified version without TensorFlow
"""

import os
import io
import base64
import logging
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
import numpy as np
import cv2
from PIL import Image
import json
import sqlite3
from notification_system import NotificationSystem
from simple_model_predictor import SimpleModelPredictor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MODEL_PATH'] = 'models/eye_disease_model.joblib'
app.config['DATABASE'] = 'eye_disease_detection.db'

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

# Initialize components
model_predictor = SimpleModelPredictor(app.config['MODEL_PATH'])
notification_system = NotificationSystem()

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def init_database():
    """Initialize SQLite database"""
    conn = sqlite3.connect(app.config['DATABASE'])
    cursor = conn.cursor()
    
    # Create predictions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            user_id TEXT,
            image_path TEXT
        )
    ''')
    
    # Create notifications table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER,
            message TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'pending',
            FOREIGN KEY (prediction_id) REFERENCES predictions (id)
        )
    ''')
    
    conn.commit()
    conn.close()

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and prediction"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            # Save uploaded file
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_filename = f"{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)
            
            # Get user ID from request (optional)
            user_id = request.form.get('user_id', 'anonymous')
            
            # Process image and get prediction
            prediction_result = model_predictor.predict(filepath)
            
            # Store prediction in database
            conn = sqlite3.connect(app.config['DATABASE'])
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO predictions (filename, prediction, confidence, user_id, image_path)
                VALUES (?, ?, ?, ?, ?)
            ''', (filename, prediction_result['disease'], prediction_result['confidence'], user_id, filepath))
            
            prediction_id = cursor.lastrowid
            conn.commit()
            conn.close()
            
            # Send notification for serious conditions
            if prediction_result['confidence'] > 0.8 and prediction_result['disease'] != 'Normal':
                notification_system.send_notification(prediction_id, prediction_result)
            
            # Return prediction result
            response = {
                'success': True,
                'prediction': prediction_result['disease'],
                'confidence': float(prediction_result['confidence']),
                'filename': filename,
                'timestamp': datetime.now().isoformat(),
                'recommendations': get_recommendations(prediction_result['disease'])
            }
            
            return jsonify(response)
        
        return jsonify({'error': 'Invalid file type'}), 400
        
    except Exception as e:
        logger.error(f"Error processing upload: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/predictions')
def get_predictions():
    """Get all predictions from database"""
    try:
        conn = sqlite3.connect(app.config['DATABASE'])
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, filename, prediction, confidence, timestamp, user_id
            FROM predictions
            ORDER BY timestamp DESC
            LIMIT 100
        ''')
        
        predictions = []
        for row in cursor.fetchall():
            predictions.append({
                'id': row[0],
                'filename': row[1],
                'prediction': row[2],
                'confidence': row[3],
                'timestamp': row[4],
                'user_id': row[5]
            })
        
        conn.close()
        return jsonify(predictions)
        
    except Exception as e:
        logger.error(f"Error fetching predictions: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/health')
def health_check():
    """Health check endpoint for load balancer"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': model_predictor.is_model_loaded()
    })

@app.route('/metrics')
def metrics():
    """Metrics endpoint for monitoring"""
    try:
        conn = sqlite3.connect(app.config['DATABASE'])
        cursor = conn.cursor()
        
        # Get total predictions
        cursor.execute('SELECT COUNT(*) FROM predictions')
        total_predictions = cursor.fetchone()[0]
        
        # Get predictions by disease type
        cursor.execute('''
            SELECT prediction, COUNT(*) as count
            FROM predictions
            GROUP BY prediction
        ''')
        disease_stats = dict(cursor.fetchall())
        
        # Get average confidence
        cursor.execute('SELECT AVG(confidence) FROM predictions')
        avg_confidence = cursor.fetchone()[0] or 0
        
        conn.close()
        
        return jsonify({
            'total_predictions': total_predictions,
            'disease_statistics': disease_stats,
            'average_confidence': round(avg_confidence, 3),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error fetching metrics: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

def get_recommendations(disease):
    """Get recommendations based on predicted disease"""
    recommendations = {
        'Normal': ['Continue regular eye checkups', 'Maintain good eye hygiene'],
        'Diabetic Retinopathy': ['Consult an ophthalmologist immediately', 'Monitor blood sugar levels', 'Regular eye examinations'],
        'Glaucoma': ['Seek immediate medical attention', 'Regular eye pressure monitoring', 'Follow treatment plan'],
        'Macular Degeneration': ['Consult retinal specialist', 'Consider nutritional supplements', 'Regular monitoring'],
        'Cataract': ['Schedule eye examination', 'Consider surgical options', 'Protect eyes from UV light']
    }
    
    return recommendations.get(disease, ['Consult with an eye care professional'])

if __name__ == '__main__':
    # Initialize database
    init_database()
    
    # Load model
    model_predictor.load_model()
    
    # Start application
    if __name__ == "__main__":
        import sys
        port = int(os.environ.get("PORT", 5000))
        if "--port" in sys.argv:
            port = int(sys.argv[sys.argv.index("--port") + 1])
        print(f"Starting Eye Disease Detection System...")
        print(f"Web Interface: http://localhost:{port}")
        print(f"Health Check: http://localhost:{port}/health")
        print(f"Metrics: http://localhost:{port}/metrics")
        print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
        print(f"Model loaded: {model_predictor.is_model_loaded()}")
        app.run(host="0.0.0.0", port=port, debug=True)
