import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import json
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# Parameters
batch_size = 32
img_height = 150
img_width = 150
data_dir = 'professional_labeled_images/classification'

def build_advanced_cnn(num_classes):
    """Build advanced CNN with batch normalization and dropout"""
    
    model = Sequential([
        Input(shape=(img_height, img_width, 3)),
        
        # First Convolutional Block
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        # Second Convolutional Block
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        # Third Convolutional Block
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        # Fourth Convolutional Block
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        # Classification layers
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile with advanced optimizer
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_5_accuracy']
    )
    
    return model

def create_advanced_generators():
    """Create advanced data generators with extensive augmentation"""
    
    # Advanced data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=False,  # Don't flip financial charts
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )
    
    # Simple rescaling for validation
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    validation_generator = val_datagen.flow_from_directory(
        os.path.join(data_dir, 'val'),
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, validation_generator

def compute_class_weights(train_generator):
    """Compute class weights to handle class imbalance"""
    
    # Get class distribution
    class_counts = {}
    for class_name, class_idx in train_generator.class_indices.items():
        class_counts[class_idx] = 0
    
    # Count samples per class
    for i in range(len(train_generator.filenames)):
        class_idx = train_generator.classes[i]
        class_counts[class_idx] += 1
    
    # Compute balanced weights
    total_samples = sum(class_counts.values())
    class_weights = {}
    
    for class_idx, count in class_counts.items():
        class_weights[class_idx] = total_samples / (len(class_counts) * count)
    
    print(f"📊 Class weights computed for balancing:")
    for class_name, class_idx in train_generator.class_indices.items():
        print(f"  {class_name}: {class_weights[class_idx]:.3f}")
    
    return class_weights

if __name__ == '__main__':
    print("🚀 Starting Advanced Multi-Class CNN Training...")
    
    # Create data generators
    train_gen, val_gen = create_advanced_generators()
    
    num_classes = len(train_gen.class_indices)
    print(f"📊 Dataset Information:")
    print(f"  Number of classes: {num_classes}")
    print(f"  Training samples: {train_gen.samples}")
    print(f"  Validation samples: {val_gen.samples}")
    print(f"  Classes: {list(train_gen.class_indices.keys())}")
    
    # Compute class weights for balancing
    class_weights = compute_class_weights(train_gen)
    
    # Build advanced model
    print("\n🏗️ Building Advanced CNN Architecture...")
    model = build_advanced_cnn(num_classes)
    model.summary()
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Advanced callbacks
    callbacks = [
        ModelCheckpoint(
            'models/best_professional_cnn.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1,
            save_weights_only=False
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1,
            min_delta=0.001
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=8,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Train model with class weights
    print("\n🔥 Starting Advanced Training...")
    epochs = 50
    
    history = model.fit(
        train_gen,
        steps_per_epoch=train_gen.samples // batch_size,
        epochs=epochs,
        validation_data=val_gen,
        validation_steps=val_gen.samples // batch_size,
        callbacks=callbacks,
        class_weight=class_weights,  # Apply class balancing
        verbose=1
    )
    
    # Save final model
    model.save('models/professional_cnn_final.h5')
    
    # Save class indices and training info
    with open('models/class_indices.json', 'w') as f:
        json.dump(train_gen.class_indices, f, indent=2)
    
    with open('models/training_info.json', 'w') as f:
        training_info = {
            'num_classes': num_classes,
            'training_samples': train_gen.samples,
            'validation_samples': val_gen.samples,
            'epochs_trained': len(history.history['loss']),
            'class_weights': class_weights,
            'classes': list(train_gen.class_indices.keys())
        }
        json.dump(training_info, f, indent=2)
    
    # Create comprehensive training plots
    print("\n📊 Generating Training Analysis Plots...")
    
    plt.figure(figsize=(15, 10))
    
    # Accuracy plot
    plt.subplot(2, 3, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    plt.title('Model Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Loss plot
    plt.subplot(2, 3, 2)
    plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    plt.title('Model Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Top-5 Accuracy plot
    plt.subplot(2, 3, 3)
    plt.plot(history.history['top_5_accuracy'], label='Training Top-5', linewidth=2)
    plt.plot(history.history['val_top_5_accuracy'], label='Validation Top-5', linewidth=2)
    plt.title('Top-5 Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Top-5 Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Learning Rate plot (if available)
    if 'lr' in history.history:
        plt.subplot(2, 3, 4)
        plt.plot(history.history['lr'], linewidth=2, color='orange')
        plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
    
    # Training vs Validation Accuracy Difference
    plt.subplot(2, 3, 5)
    acc_diff = np.array(history.history['accuracy']) - np.array(history.history['val_accuracy'])
    plt.plot(acc_diff, linewidth=2, color='purple')
    plt.title('Overfitting Monitor', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Train - Val Accuracy')
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    plt.grid(True, alpha=0.3)
    
    # Final metrics summary
    plt.subplot(2, 3, 6)
    final_metrics = [
        f"Final Val Accuracy: {history.history['val_accuracy'][-1]:.4f}",
        f"Final Val Top-5: {history.history['val_top_5_accuracy'][-1]:.4f}",
        f"Final Val Loss: {history.history['val_loss'][-1]:.4f}",
        f"Total Classes: {num_classes}",
        f"Training Samples: {train_gen.samples}",
        f"Validation Samples: {val_gen.samples}"
    ]
    
    plt.text(0.1, 0.9, '\n'.join(final_metrics), fontsize=10, 
             verticalalignment='top', transform=plt.gca().transAxes,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    plt.axis('off')
    plt.title('Training Summary', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('models/comprehensive_training_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Final evaluation
    print("\n📈 Final Model Evaluation:")
    val_loss, val_acc, val_top5 = model.evaluate(val_gen, verbose=0)
    print(f"  Validation Accuracy: {val_acc:.4f}")
    print(f"  Validation Top-5 Accuracy: {val_top5:.4f}")
    print(f"  Validation Loss: {val_loss:.4f}")
    
    print(f"\n✅ Advanced CNN Training Completed Successfully!")
    print(f"📁 Models saved to:")
    print(f"  - models/best_professional_cnn.h5 (best model)")
    print(f"  - models/professional_cnn_final.h5 (final model)")
    print(f"  - models/class_indices.json (class mapping)")
    print(f"  - models/training_info.json (training metadata)")
    print(f"  - models/comprehensive_training_analysis.png (training plots)")
