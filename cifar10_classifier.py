"""
CIFAR-10 Image Classification using Convolutional Neural Networks
Dataset: 60,000 32x32 color images across 10 classes
Classes: Airplanes, Cars, Birds, Cats, Deer, Dogs, Frogs, Horses, Ships, Trucks
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# TensorFlow/Keras imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, 
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class CIFAR10Classifier:
    """CIFAR-10 Image Classification System"""
    
    def __init__(self):
        """Initialize the classifier"""
        self.class_names = [
            'Airplane', 'Car', 'Bird', 'Cat', 'Deer',
            'Dog', 'Frog', 'Horse', 'Ship', 'Truck'
        ]
        self.model = None
        self.history = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        
    def load_data(self):
        """Load and prepare CIFAR-10 dataset"""
        print("Loading CIFAR-10 dataset...")
        
        # Load dataset
        (self.X_train, self.y_train), (self.X_test, self.y_test) = cifar10.load_data()
        
        print(f"Training data shape: {self.X_train.shape}")
        print(f"Training labels shape: {self.y_train.shape}")
        print(f"Test data shape: {self.X_test.shape}")
        print(f"Test labels shape: {self.y_test.shape}")
        
        return self.X_train, self.y_train, self.X_test, self.y_test
    
    def explore_data(self):
        """Explore and visualize the dataset"""
        print("\nExploring dataset...")
        
        # Display sample image
        plt.figure(figsize=(5, 5))
        sample_idx = 30009
        plt.imshow(self.X_train[sample_idx])
        plt.title(f'Class: {self.class_names[self.y_train[sample_idx][0]]}')
        plt.axis('off')
        plt.show()
        
        # Display grid of random images
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        axes = axes.ravel()
        
        for i in range(16):
            idx = np.random.randint(0, len(self.X_train))
            axes[i].imshow(self.X_train[idx])
            axes[i].set_title(self.class_names[self.y_train[idx][0]])
            axes[i].axis('off')
        
        plt.suptitle('Sample Images from CIFAR-10 Dataset', fontsize=16, y=0.95)
        plt.tight_layout()
        plt.show()
    
    def preprocess_data(self):
        """Preprocess images and labels"""
        print("\nPreprocessing data...")
        
        # Convert to float and normalize
        self.X_train = self.X_train.astype('float32') / 255.0
        self.X_test = self.X_test.astype('float32') / 255.0
        
        # One-hot encode labels
        num_classes = 10
        self.y_train = keras.utils.to_categorical(self.y_train, num_classes)
        self.y_test = keras.utils.to_categorical(self.y_test, num_classes)
        
        print(f"Preprocessed X_train shape: {self.X_train.shape}")
        print(f"Preprocessed y_train shape: {self.y_train.shape}")
        
        return self.X_train, self.y_train, self.X_test, self.y_test
    
    def build_model(self, input_shape=(32, 32, 3)):
        """Build CNN model architecture"""
        print("\nBuilding CNN model...")
        
        model = Sequential([
            # First Convolutional Block
            Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=input_shape),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Second Convolutional Block
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Third Convolutional Block
            Conv2D(256, (3, 3), activation='relu', padding='same'),
            Conv2D(256, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Fully Connected Layers
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.5),
            
            # Output Layer
            Dense(10, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            loss='categorical_crossentropy',
            optimizer=Adam(learning_rate=0.001),
            metrics=['accuracy']
        )
        
        model.summary()
        self.model = model
        return model
    
    def train_model(self, epochs=10, batch_size=32, validation_split=0.2):
        """Train the CNN model"""
        print("\nTraining model...")
        
        # Callbacks for better training
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            ModelCheckpoint('best_model.h5', monitor='val_accuracy', save_best_only=True)
        ]
        
        # Train model
        self.history = self.model.fit(
            self.X_train, self.y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def evaluate_model(self):
        """Evaluate model performance"""
        print("\nEvaluating model...")
        
        # Test accuracy
        test_loss, test_accuracy = self.model.evaluate(self.X_test, self.y_test, verbose=0)
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Predictions
        y_pred = self.model.predict(self.X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(self.y_test, axis=1)
        
        # Plot training history
        self.plot_training_history()
        
        # Confusion matrix
        self.plot_confusion_matrix(y_true_classes, y_pred_classes)
        
        # Visualize predictions
        self.visualize_predictions(y_true_classes, y_pred_classes)
        
        return test_accuracy
    
    def plot_training_history(self):
        """Plot training and validation metrics"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot loss
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.show()
    
    def visualize_predictions(self, y_true, y_pred, num_samples=25):
        """Visualize predictions vs true labels"""
        plt.figure(figsize=(15, 15))
        
        indices = np.random.choice(len(self.X_test), num_samples, replace=False)
        
        for i, idx in enumerate(indices):
            plt.subplot(5, 5, i + 1)
            plt.imshow(self.X_test[idx])
            
            # Color code predictions
            if y_pred[idx] == y_true[idx]:
                color = 'green'
                title = f'✓ {self.class_names[y_pred[idx]]}'
            else:
                color = 'red'
                title = f'✗ Pred: {self.class_names[y_pred[idx]]}\nTrue: {self.class_names[y_true[idx]]}'
            
            plt.title(title, color=color, fontsize=10)
            plt.axis('off')
        
        plt.suptitle('Model Predictions (Green=Correct, Red=Incorrect)', fontsize=14)
        plt.tight_layout()
        plt.show()
    
    def train_with_augmentation(self, epochs=10, batch_size=32):
        """Train model with data augmentation"""
        print("\nTraining with data augmentation...")
        
        # Create data augmentation generator
        datagen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            vertical_flip=False,
            zoom_range=0.1
        )
        
        datagen.fit(self.X_train)
        
        # Train with augmentation
        self.history = self.model.fit(
            datagen.flow(self.X_train, self.y_train, batch_size=batch_size),
            epochs=epochs,
            validation_data=(self.X_test, self.y_test),
            verbose=1
        )
        
        return self.history
    
    def save_model(self, model_name='cifar10_cnn_model.h5'):
        """Save trained model"""
        print(f"\nSaving model as '{model_name}'...")
        
        # Create directory if it doesn't exist
        os.makedirs('saved_models', exist_ok=True)
        
        # Save model
        model_path = os.path.join('saved_models', model_name)
        self.model.save(model_path)
        print(f"Model saved to {model_path}")
        
        return model_path
    
    def load_model(self, model_path):
        """Load trained model"""
        print(f"\nLoading model from '{model_path}'...")
        self.model = keras.models.load_model(model_path)
        print("Model loaded successfully")
        return self.model


def main():
    """Main execution function"""
    print("=" * 60)
    print("CIFAR-10 IMAGE CLASSIFICATION WITH CNN")
    print("=" * 60)
    
    # Initialize classifier
    classifier = CIFAR10Classifier()
    
    # Step 1: Load data
    classifier.load_data()
    
    # Step 2: Explore data
    classifier.explore_data()
    
    # Step 3: Preprocess data
    classifier.preprocess_data()
    
    # Step 4: Build model
    classifier.build_model()
    
    # Step 5: Train model (basic)
    print("\n" + "=" * 60)
    print("BASIC TRAINING (NO AUGMENTATION)")
    print("=" * 60)
    classifier.train_model(epochs=10, batch_size=64)
    
    # Step 6: Evaluate model
    classifier.evaluate_model()
    
    # Step 7: Save basic model
    classifier.save_model('cifar10_basic_model.h5')
    
    # Step 8: Train with augmentation
    print("\n" + "=" * 60)
    print("ADVANCED TRAINING (WITH DATA AUGMENTATION)")
    print("=" * 60)
    
    # Rebuild model for augmentation training
    classifier.build_model()
    classifier.train_with_augmentation(epochs=10, batch_size=64)
    
    # Evaluate augmented model
    classifier.evaluate_model()
    
    # Save augmented model
    classifier.save_model('cifar10_augmented_model.h5')
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    
    return classifier


if __name__ == "__main__":
    # Run the classification pipeline
    model = main()
    
    # Example: Make a prediction on a single image
    print("\nExample Prediction:")
    sample_idx = 0
    sample_image = model.X_test[sample_idx:sample_idx+1]
    prediction = model.model.predict(sample_image)
    predicted_class = np.argmax(prediction, axis=1)[0]
    
    print(f"Predicted class: {model.class_names[predicted_class]}")
    print(f"Confidence: {prediction[0][predicted_class]:.2%}")
    
    # Show the image
    plt.figure(figsize=(3, 3))
    plt.imshow(model.X_test[sample_idx])
    plt.title(f'Prediction: {model.class_names[predicted_class]}')
    plt.axis('off')
    plt.show()