"""
Model Optimization and Training Script
Handles model training, optimization, and performance tuning
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, optimizers, callbacks
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import json
import logging
from datetime import datetime
import joblib

logger = logging.getLogger(__name__)

class ModelOptimizer:
    """Handles model training and optimization"""
    
    def __init__(self, data_dir='processed_data', model_dir='models'):
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.class_names = [
            'Normal',
            'Diabetic Retinopathy', 
            'Glaucoma',
            'Macular Degeneration',
            'Cataract'
        ]
        
        # Create model directory
        os.makedirs(model_dir, exist_ok=True)
        
        # Set up GPU if available
        self.setup_gpu()
    
    def setup_gpu(self):
        """Configure GPU settings for optimal performance"""
        try:
            gpus = tf.config.experimental.list_physical_devices('GPU')
            if gpus:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                logger.info(f"GPU available: {len(gpus)} device(s)")
            else:
                logger.info("No GPU available, using CPU")
        except Exception as e:
            logger.error(f"Error setting up GPU: {str(e)}")
    
    def load_data(self):
        """Load preprocessed data"""
        try:
            # Load training data
            X_train = np.load(os.path.join(self.data_dir, 'X_train.npy'))
            y_train = np.load(os.path.join(self.data_dir, 'y_train.npy'))
            
            # Load validation data
            X_val = np.load(os.path.join(self.data_dir, 'X_val.npy'))
            y_val = np.load(os.path.join(self.data_dir, 'y_val.npy'))
            
            # Load test data
            X_test = np.load(os.path.join(self.data_dir, 'X_test.npy'))
            y_test = np.load(os.path.join(self.data_dir, 'y_test.npy'))
            
            logger.info(f"Data loaded - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
            
            return (X_train, y_train), (X_val, y_val), (X_test, y_test)
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            return None
    
    def create_base_model(self):
        """Create base CNN model architecture"""
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=(224, 224, 3)),
            
            # Convolutional layers with batch normalization
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Global average pooling instead of flatten
            layers.GlobalAveragePooling2D(),
            
            # Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(len(self.class_names), activation='softmax')
        ])
        
        return model
    
    def create_advanced_model(self):
        """Create advanced model with transfer learning"""
        # Use EfficientNet as base
        base_model = keras.applications.EfficientNetB3(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model layers initially
        base_model.trainable = False
        
        # Add custom head
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(len(self.class_names), activation='softmax')
        ])
        
        return model
    
    def compile_model(self, model, learning_rate=0.001):
        """Compile model with optimizer and loss function"""
        optimizer = optimizers.Adam(learning_rate=learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        return model
    
    def create_callbacks(self):
        """Create training callbacks"""
        callbacks_list = [
            # Early stopping
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduce learning rate on plateau
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            
            # Model checkpoint
            callbacks.ModelCheckpoint(
                filepath=os.path.join(self.model_dir, 'best_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            
            # CSV logger
            callbacks.CSVLogger(
                filename=os.path.join(self.model_dir, 'training_log.csv'),
                append=True
            ),
            
            # TensorBoard
            callbacks.TensorBoard(
                log_dir=os.path.join(self.model_dir, 'logs'),
                histogram_freq=1,
                write_graph=True,
                write_images=True
            )
        ]
        
        return callbacks_list
    
    def train_model(self, model, train_data, val_data, epochs=50, batch_size=32):
        """Train the model"""
        (X_train, y_train), (X_val, y_val) = train_data, val_data
        
        # Convert labels to categorical
        y_train_cat = keras.utils.to_categorical(y_train, len(self.class_names))
        y_val_cat = keras.utils.to_categorical(y_val, len(self.class_names))
        
        # Create callbacks
        callbacks_list = self.create_callbacks()
        
        # Train model
        history = model.fit(
            X_train, y_train_cat,
            validation_data=(X_val, y_val_cat),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks_list,
            verbose=1
        )
        
        return history
    
    def fine_tune_model(self, model, train_data, val_data, epochs=20, batch_size=16):
        """Fine-tune the model with unfrozen layers"""
        (X_train, y_train), (X_val, y_val) = train_data, val_data
        
        # Unfreeze base model layers
        model.layers[0].trainable = True
        
        # Recompile with lower learning rate
        model = self.compile_model(model, learning_rate=0.0001)
        
        # Convert labels to categorical
        y_train_cat = keras.utils.to_categorical(y_train, len(self.class_names))
        y_val_cat = keras.utils.to_categorical(y_val, len(self.class_names))
        
        # Create callbacks for fine-tuning
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-8,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath=os.path.join(self.model_dir, 'fine_tuned_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Fine-tune model
        history = model.fit(
            X_train, y_train_cat,
            validation_data=(X_val, y_val_cat),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks_list,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, model, test_data):
        """Evaluate model performance"""
        X_test, y_test = test_data
        
        # Convert labels to categorical
        y_test_cat = keras.utils.to_categorical(y_test, len(self.class_names))
        
        # Evaluate model
        test_loss, test_accuracy, test_top3_accuracy = model.evaluate(
            X_test, y_test_cat, verbose=1
        )
        
        # Get predictions
        y_pred = model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Generate classification report
        report = classification_report(
            y_test, y_pred_classes,
            target_names=self.class_names,
            output_dict=True
        )
        
        # Generate confusion matrix
        cm = confusion_matrix(y_test, y_pred_classes)
        
        # Calculate additional metrics
        metrics = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_accuracy),
            'test_top3_accuracy': float(test_top3_accuracy),
            'classification_report': report,
            'confusion_matrix': cm.tolist()
        }
        
        return metrics
    
    def plot_training_history(self, history, save_path=None):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot training & validation accuracy
        axes[0, 0].plot(history.history['accuracy'])
        axes[0, 0].plot(history.history['val_accuracy'])
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].legend(['Train', 'Validation'], loc='upper left')
        
        # Plot training & validation loss
        axes[0, 1].plot(history.history['loss'])
        axes[0, 1].plot(history.history['val_loss'])
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].legend(['Train', 'Validation'], loc='upper left')
        
        # Plot learning rate if available
        if 'lr' in history.history:
            axes[1, 0].plot(history.history['lr'])
            axes[1, 0].set_title('Learning Rate')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].set_xlabel('Epoch')
        
        # Plot top-3 accuracy if available
        if 'top_3_accuracy' in history.history:
            axes[1, 1].plot(history.history['top_3_accuracy'])
            axes[1, 1].plot(history.history['val_top_3_accuracy'])
            axes[1, 1].set_title('Top-3 Accuracy')
            axes[1, 1].set_ylabel('Top-3 Accuracy')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].legend(['Train', 'Validation'], loc='upper left')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_confusion_matrix(self, cm, save_path=None):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def optimize_hyperparameters(self, train_data, val_data):
        """Optimize hyperparameters using grid search"""
        # Define parameter grid
        param_grid = {
            'learning_rate': [0.001, 0.0005, 0.0001],
            'batch_size': [16, 32, 64],
            'dropout_rate': [0.3, 0.5, 0.7]
        }
        
        best_score = 0
        best_params = None
        results = []
        
        for lr in param_grid['learning_rate']:
            for batch_size in param_grid['batch_size']:
                for dropout_rate in param_grid['dropout_rate']:
                    logger.info(f"Testing: lr={lr}, batch_size={batch_size}, dropout={dropout_rate}")
                    
                    # Create model with current parameters
                    model = self.create_base_model()
                    model = self.compile_model(model, learning_rate=lr)
                    
                    # Train model
                    history = self.train_model(
                        model, train_data, val_data,
                        epochs=10,  # Reduced for speed
                        batch_size=batch_size
                    )
                    
                    # Evaluate model
                    metrics = self.evaluate_model(model, val_data)
                    val_accuracy = metrics['test_accuracy']
                    
                    results.append({
                        'learning_rate': lr,
                        'batch_size': batch_size,
                        'dropout_rate': dropout_rate,
                        'val_accuracy': val_accuracy
                    })
                    
                    if val_accuracy > best_score:
                        best_score = val_accuracy
                        best_params = {
                            'learning_rate': lr,
                            'batch_size': batch_size,
                            'dropout_rate': dropout_rate
                        }
        
        # Save results
        with open(os.path.join(self.model_dir, 'hyperparameter_results.json'), 'w') as f:
            json.dump({
                'best_params': best_params,
                'best_score': best_score,
                'all_results': results
            }, f, indent=2)
        
        return best_params, results
    
    def save_model_info(self, model, metrics, save_path=None):
        """Save model information and metrics"""
        if save_path is None:
            save_path = os.path.join(self.model_dir, 'model_info.json')
        
        model_info = {
            'timestamp': datetime.now().isoformat(),
            'model_architecture': {
                'input_shape': model.input_shape,
                'output_shape': model.output_shape,
                'total_params': model.count_params(),
                'trainable_params': sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
            },
            'class_names': self.class_names,
            'metrics': metrics
        }
        
        with open(save_path, 'w') as f:
            json.dump(model_info, f, indent=2)
        
        logger.info(f"Model info saved to {save_path}")
    
    def run_full_training_pipeline(self):
        """Run the complete training pipeline"""
        logger.info("Starting full training pipeline...")
        
        # Load data
        data = self.load_data()
        if data is None:
            logger.error("Failed to load data")
            return
        
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = data
        train_data = (X_train, y_train)
        val_data = (X_val, y_val)
        test_data = (X_test, y_test)
        
        # Create and train base model
        logger.info("Creating and training base model...")
        model = self.create_base_model()
        model = self.compile_model(model)
        
        # Train model
        history = self.train_model(model, train_data, val_data, epochs=30)
        
        # Fine-tune model
        logger.info("Fine-tuning model...")
        history_finetune = self.fine_tune_model(model, train_data, val_data, epochs=15)
        
        # Evaluate model
        logger.info("Evaluating model...")
        metrics = self.evaluate_model(model, test_data)
        
        # Save final model
        model.save(os.path.join(self.model_dir, 'eye_disease_model.h5'))
        logger.info("Final model saved")
        
        # Save model info
        self.save_model_info(model, metrics)
        
        # Plot results
        self.plot_training_history(history, 
                                 os.path.join(self.model_dir, 'training_history.png'))
        
        if 'confusion_matrix' in metrics:
            cm = np.array(metrics['confusion_matrix'])
            self.plot_confusion_matrix(cm, 
                                     os.path.join(self.model_dir, 'confusion_matrix.png'))
        
        logger.info("Training pipeline completed successfully")
        return model, metrics

if __name__ == '__main__':
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    # Run optimization pipeline
    optimizer = ModelOptimizer()
    
    # Check if data exists, if not create sample data
    if not os.path.exists('processed_data'):
        logger.info("No processed data found, creating sample data...")
        from data_preprocessing import DataPreprocessor
        preprocessor = DataPreprocessor()
        preprocessor.run_preprocessing_pipeline()
    
    # Run training
    model, metrics = optimizer.run_full_training_pipeline()
    
    print(f"Final model accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Final model top-3 accuracy: {metrics['test_top3_accuracy']:.4f}")
