"""
Notification System for Eye Disease Detection
Handles alerts and reporting for serious conditions
"""

import smtplib
import sqlite3
import json
import logging
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import os

logger = logging.getLogger(__name__)

class NotificationSystem:
    """Handles notifications and reporting"""
    
    def __init__(self, database_path='eye_disease_detection.db'):
        self.database_path = database_path
        self.smtp_server = os.environ.get('SMTP_SERVER', 'smtp.gmail.com')
        self.smtp_port = int(os.environ.get('SMTP_PORT', '587'))
        self.email_user = os.environ.get('EMAIL_USER', '')
        self.email_password = os.environ.get('EMAIL_PASSWORD', '')
        
    def send_notification(self, prediction_id, prediction_result):
        """Send notification for serious prediction"""
        try:
            # Store notification in database
            self.store_notification(prediction_id, prediction_result)
            
            # Send email notification if configured
            if self.email_user and self.email_password:
                self.send_email_notification(prediction_id, prediction_result)
            
            # Log the notification
            logger.info(f"Notification sent for prediction {prediction_id}")
            
        except Exception as e:
            logger.error(f"Error sending notification: {str(e)}")
    
    def store_notification(self, prediction_id, prediction_result):
        """Store notification in database"""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()
            
            message = f"High-risk prediction detected: {prediction_result['disease']} " \
                     f"(confidence: {prediction_result['confidence']:.2%})"
            
            cursor.execute('''
                INSERT INTO notifications (prediction_id, message, status)
                VALUES (?, ?, ?)
            ''', (prediction_id, message, 'sent'))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error storing notification: {str(e)}")
    
    def send_email_notification(self, prediction_id, prediction_result):
        """Send email notification"""
        try:
            # Create message
            msg = MIMEMultipart()
            msg['From'] = self.email_user
            msg['To'] = self.email_user  # Could be configured for different recipients
            msg['Subject'] = f"Eye Disease Detection Alert - {prediction_result['disease']}"
            
            # Create email body
            body = f"""
            Eye Disease Detection System Alert
            
            A high-risk prediction has been detected:
            
            Disease: {prediction_result['disease']}
            Confidence: {prediction_result['confidence']:.2%}
            Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            Prediction ID: {prediction_id}
            
            This requires immediate medical attention.
            
            Best regards,
            Eye Disease Detection System
            """
            
            msg.attach(MIMEText(body, 'plain'))
            
            # Send email
            server = smtplib.SMTP(self.smtp_server, self.smtp_port)
            server.starttls()
            server.login(self.email_user, self.email_password)
            text = msg.as_string()
            server.sendmail(self.email_user, self.email_user, text)
            server.quit()
            
            logger.info("Email notification sent successfully")
            
        except Exception as e:
            logger.error(f"Error sending email notification: {str(e)}")
    
    def get_notifications(self, limit=50):
        """Get recent notifications"""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT n.id, n.prediction_id, n.message, n.timestamp, n.status,
                       p.filename, p.prediction, p.confidence
                FROM notifications n
                LEFT JOIN predictions p ON n.prediction_id = p.id
                ORDER BY n.timestamp DESC
                LIMIT ?
            ''', (limit,))
            
            notifications = []
            for row in cursor.fetchall():
                notifications.append({
                    'id': row[0],
                    'prediction_id': row[1],
                    'message': row[2],
                    'timestamp': row[3],
                    'status': row[4],
                    'filename': row[5],
                    'prediction': row[6],
                    'confidence': row[7]
                })
            
            conn.close()
            return notifications
            
        except Exception as e:
            logger.error(f"Error fetching notifications: {str(e)}")
            return []
    
    def generate_report(self, start_date=None, end_date=None):
        """Generate comprehensive report"""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()
            
            # Base query
            query = '''
                SELECT prediction, COUNT(*) as count, AVG(confidence) as avg_confidence
                FROM predictions
            '''
            params = []
            
            if start_date and end_date:
                query += ' WHERE timestamp BETWEEN ? AND ?'
                params.extend([start_date, end_date])
            
            query += ' GROUP BY prediction ORDER BY count DESC'
            
            cursor.execute(query, params)
            disease_stats = []
            for row in cursor.fetchall():
                disease_stats.append({
                    'disease': row[0],
                    'count': row[1],
                    'average_confidence': round(row[2], 3)
                })
            
            # Get total predictions
            total_query = 'SELECT COUNT(*) FROM predictions'
            if start_date and end_date:
                total_query += ' WHERE timestamp BETWEEN ? AND ?'
                cursor.execute(total_query, params)
            else:
                cursor.execute(total_query)
            
            total_predictions = cursor.fetchone()[0]
            
            # Get high-risk predictions
            high_risk_query = '''
                SELECT COUNT(*) FROM predictions 
                WHERE confidence > 0.8 AND prediction != 'Normal'
            '''
            if start_date and end_date:
                high_risk_query += ' AND timestamp BETWEEN ? AND ?'
                cursor.execute(high_risk_query, params)
            else:
                cursor.execute(high_risk_query)
            
            high_risk_count = cursor.fetchone()[0]
            
            conn.close()
            
            report = {
                'generated_at': datetime.now().isoformat(),
                'period': {
                    'start_date': start_date,
                    'end_date': end_date
                },
                'summary': {
                    'total_predictions': total_predictions,
                    'high_risk_predictions': high_risk_count,
                    'high_risk_percentage': round((high_risk_count / total_predictions * 100), 2) if total_predictions > 0 else 0
                },
                'disease_statistics': disease_stats
            }
            
            return report
            
        except Exception as e:
            logger.error(f"Error generating report: {str(e)}")
            return None
    
    def save_report_to_file(self, report, filename=None):
        """Save report to JSON file"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"reports/eye_disease_report_{timestamp}.json"
            
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            
            with open(filename, 'w') as f:
                json.dump(report, f, indent=2)
            
            logger.info(f"Report saved to {filename}")
            return filename
            
        except Exception as e:
            logger.error(f"Error saving report: {str(e)}")
            return None
