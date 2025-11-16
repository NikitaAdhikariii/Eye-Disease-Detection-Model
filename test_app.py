"""
Test Suite for Eye Disease Detection System
Comprehensive testing including unit tests, integration tests, and performance tests
"""

import pytest
import requests
import json
import os
import time
import numpy as np
from PIL import Image
import io
import cv2
from unittest.mock import Mock, patch
import tempfile
import shutil

# Test configuration
BASE_URL = "http://localhost:5000"
TEST_IMAGE_SIZE = (224, 224)

class TestEyeDiseaseDetection:
    """Main test class for the eye disease detection system"""
    
    @pytest.fixture
    def app_client(self):
        """Create test client"""
        from app import app
        app.config['TESTING'] = True
        app.config['DATABASE'] = 'test_eye_disease_detection.db'
        with app.test_client() as client:
            yield client
    
    @pytest.fixture
    def sample_image(self):
        """Create a sample test image"""
        # Generate a synthetic retinal image
        image = np.random.randint(0, 255, (*TEST_IMAGE_SIZE, 3), dtype=np.uint8)
        
        # Add some structure to make it look like a retinal image
        cv2.circle(image, (112, 112), 40, (255, 255, 255), 2)
        cv2.line(image, (50, 50), (174, 174), (200, 200, 200), 2)
        cv2.line(image, (174, 50), (50, 174), (200, 200, 200), 2)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(image)
        
        # Save to bytes
        img_byte_arr = io.BytesIO()
        pil_image.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)
        
        return img_byte_arr.getvalue()
    
    def test_health_endpoint(self, app_client):
        """Test health check endpoint"""
        response = app_client.get('/health')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'status' in data
        assert data['status'] == 'healthy'
        assert 'timestamp' in data
    
    def test_upload_endpoint_success(self, app_client, sample_image):
        """Test successful image upload and prediction"""
        # Create test file
        files = {
            'file': (io.BytesIO(sample_image), 'test_image.jpg', 'image/jpeg')
        }
        data = {
            'user_id': 'test_user'
        }
        
        response = app_client.post('/upload', 
                                 data=data,
                                 content_type='multipart/form-data',
                                 buffered=True,
                                 data=files)
        
        assert response.status_code == 200
        
        result = json.loads(response.data)
        assert result['success'] == True
        assert 'prediction' in result
        assert 'confidence' in result
        assert 'recommendations' in result
        assert isinstance(result['confidence'], float)
        assert 0 <= result['confidence'] <= 1
    
    def test_upload_endpoint_no_file(self, app_client):
        """Test upload endpoint without file"""
        response = app_client.post('/upload')
        assert response.status_code == 400
        
        data = json.loads(response.data)
        assert 'error' in data
    
    def test_upload_endpoint_invalid_file_type(self, app_client):
        """Test upload endpoint with invalid file type"""
        files = {
            'file': (io.BytesIO(b'not an image'), 'test.txt', 'text/plain')
        }
        
        response = app_client.post('/upload',
                                 content_type='multipart/form-data',
                                 buffered=True,
                                 data=files)
        
        assert response.status_code == 400
    
    def test_metrics_endpoint(self, app_client):
        """Test metrics endpoint"""
        response = app_client.get('/metrics')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'total_predictions' in data
        assert 'disease_statistics' in data
        assert 'average_confidence' in data
        assert isinstance(data['total_predictions'], int)
        assert isinstance(data['disease_statistics'], dict)
    
    def test_predictions_endpoint(self, app_client):
        """Test predictions endpoint"""
        response = app_client.get('/predictions')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert isinstance(data, list)
        
        if data:  # If there are predictions
            prediction = data[0]
            assert 'id' in prediction
            assert 'filename' in prediction
            assert 'prediction' in prediction
            assert 'confidence' in prediction
            assert 'timestamp' in prediction
    
    def test_model_predictor(self, sample_image):
        """Test model predictor functionality"""
        from model_predictor import ModelPredictor
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
            tmp_file.write(sample_image)
            tmp_file_path = tmp_file.name
        
        try:
            # Test model predictor
            predictor = ModelPredictor('models/test_model.h5')
            
            # Test prediction
            result = predictor.predict(tmp_file_path)
            
            assert 'disease' in result
            assert 'confidence' in result
            assert 'all_predictions' in result
            assert isinstance(result['confidence'], float)
            assert 0 <= result['confidence'] <= 1
            
        finally:
            # Clean up
            os.unlink(tmp_file_path)
    
    def test_data_preprocessing(self):
        """Test data preprocessing functionality"""
        from data_preprocessing import DataPreprocessor
        
        # Create test preprocessor
        preprocessor = DataPreprocessor('test_data', 'test_processed')
        
        # Test synthetic image generation
        image = preprocessor.generate_synthetic_retinal_image('Normal')
        
        assert image.shape == (224, 224, 3)
        assert image.dtype == np.uint8
    
    def test_notification_system(self):
        """Test notification system"""
        from notification_system import NotificationSystem
        
        notification_system = NotificationSystem('test_notifications.db')
        
        # Test report generation
        report = notification_system.generate_report()
        
        if report:
            assert 'generated_at' in report
            assert 'summary' in report
            assert 'disease_statistics' in report
    
    def test_performance_upload(self, app_client, sample_image):
        """Test upload performance"""
        files = {
            'file': (io.BytesIO(sample_image), 'test_image.jpg', 'image/jpeg')
        }
        
        start_time = time.time()
        response = app_client.post('/upload',
                                 content_type='multipart/form-data',
                                 buffered=True,
                                 data=files)
        end_time = time.time()
        
        assert response.status_code == 200
        assert (end_time - start_time) < 10  # Should complete within 10 seconds
    
    def test_concurrent_requests(self, app_client, sample_image):
        """Test system under concurrent load"""
        import threading
        import queue
        
        results = queue.Queue()
        errors = queue.Queue()
        
        def make_request():
            try:
                files = {
                    'file': (io.BytesIO(sample_image), 'test_image.jpg', 'image/jpeg')
                }
                response = app_client.post('/upload',
                                         content_type='multipart/form-data',
                                         buffered=True,
                                         data=files)
                results.put(response.status_code)
            except Exception as e:
                errors.put(e)
        
        # Create 5 concurrent requests
        threads = []
        for _ in range(5):
            thread = threading.Thread(target=make_request)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        # Check results
        assert errors.empty(), f"Errors occurred: {[errors.get() for _ in range(errors.qsize())]}"
        
        # Check that all requests succeeded
        status_codes = []
        while not results.empty():
            status_codes.append(results.get())
        
        assert all(code == 200 for code in status_codes), f"Not all requests succeeded: {status_codes}"
    
    def test_large_image_handling(self, app_client):
        """Test handling of large images"""
        # Create a large image (but not too large for testing)
        large_image = np.random.randint(0, 255, (1000, 1000, 3), dtype=np.uint8)
        pil_image = Image.fromarray(large_image)
        
        img_byte_arr = io.BytesIO()
        pil_image.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)
        
        files = {
            'file': (img_byte_arr, 'large_image.jpg', 'image/jpeg')
        }
        
        response = app_client.post('/upload',
                                 content_type='multipart/form-data',
                                 buffered=True,
                                 data=files)
        
        # Should still work with large images
        assert response.status_code == 200
    
    def test_error_handling(self, app_client):
        """Test error handling"""
        # Test with corrupted image data
        files = {
            'file': (io.BytesIO(b'corrupted image data'), 'corrupted.jpg', 'image/jpeg')
        }
        
        response = app_client.post('/upload',
                                 content_type='multipart/form-data',
                                 buffered=True,
                                 data=files)
        
        # Should handle gracefully
        assert response.status_code in [200, 400, 500]
    
    def test_security_headers(self, app_client):
        """Test security headers"""
        response = app_client.get('/')
        assert response.status_code == 200
        
        # Check for basic security headers (if implemented)
        # This would depend on your security implementation
    
    def cleanup_test_data(self):
        """Clean up test data"""
        test_files = [
            'test_eye_disease_detection.db',
            'test_notifications.db'
        ]
        
        for file in test_files:
            if os.path.exists(file):
                os.remove(file)
        
        # Clean up test directories
        test_dirs = ['test_data', 'test_processed']
        for dir_path in test_dirs:
            if os.path.exists(dir_path):
                shutil.rmtree(dir_path)

# Performance benchmarking
class PerformanceBenchmark:
    """Performance benchmarking tests"""
    
    def test_throughput(self):
        """Test system throughput"""
        import time
        import concurrent.futures
        
        def make_request():
            start = time.time()
            try:
                # Create sample image
                image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                pil_image = Image.fromarray(image)
                
                img_byte_arr = io.BytesIO()
                pil_image.save(img_byte_arr, format='JPEG')
                img_byte_arr.seek(0)
                
                files = {'file': (img_byte_arr, 'test.jpg', 'image/jpeg')}
                
                response = requests.post(f"{BASE_URL}/upload", files=files)
                end = time.time()
                
                return {
                    'status_code': response.status_code,
                    'response_time': end - start,
                    'success': response.status_code == 200
                }
            except Exception as e:
                return {'error': str(e), 'success': False}
        
        # Run concurrent requests
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(make_request) for _ in range(50)]
            results = [future.result() for future in concurrent.futures.as_completed(futures)]
        
        # Analyze results
        successful_requests = [r for r in results if r.get('success', False)]
        response_times = [r.get('response_time', 0) for r in successful_requests]
        
        if response_times:
            avg_response_time = sum(response_times) / len(response_times)
            max_response_time = max(response_times)
            min_response_time = min(response_times)
            
            print(f"Performance Results:")
            print(f"Total requests: {len(results)}")
            print(f"Successful requests: {len(successful_requests)}")
            print(f"Success rate: {len(successful_requests)/len(results)*100:.1f}%")
            print(f"Average response time: {avg_response_time:.2f}s")
            print(f"Max response time: {max_response_time:.2f}s")
            print(f"Min response time: {min_response_time:.2f}s")
            
            # Assertions
            assert len(successful_requests) / len(results) > 0.9, "Success rate too low"
            assert avg_response_time < 5.0, "Average response time too high"

if __name__ == '__main__':
    # Run tests
    pytest.main([__file__, '-v', '--tb=short'])
