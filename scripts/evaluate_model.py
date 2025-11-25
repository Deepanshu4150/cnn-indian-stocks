import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pandas as pd

def evaluate_professional_model():
    """Comprehensive evaluation of the professional pattern recognition model"""
    
    print("🔍 Loading Professional Pattern Recognition Model...")
    
    # Load best model
    model = load_model('models/best_professional_cnn.h5')
    
    # Load class indices and training info
    with open('models/class_indices.json', 'r') as f:
        class_indices = json.load(f)
    
    with open('models/training_info.json', 'r') as f:
        training_info = json.load(f)
    
    index_to_class = {v: k for k, v in class_indices.items()}
    num_classes = len(class_indices)
    
    print(f"📊 Model Information:")
    print(f"  Classes: {num_classes}")
    print(f"  Training samples: {training_info['training_samples']}")
    print(f"  Validation samples: {training_info['validation_samples']}")
    
    # Prepare validation data generator
    val_datagen = ImageDataGenerator(rescale=1./255)
    val_generator = val_datagen.flow_from_directory(
        'professional_labeled_images/classification/val',
        target_size=(150, 150),
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )
    
    print(f"  Evaluation samples: {val_generator.samples}")
    
    # Generate predictions
    print("\n🎯 Generating Comprehensive Predictions...")
    predictions = model.predict(val_generator, verbose=1)
    
    # Get true and predicted classes
    true_classes = val_generator.classes[:len(predictions)]
    predicted_classes = np.argmax(predictions, axis=1)
    
    # Calculate accuracies
    accuracy = np.mean(true_classes == predicted_classes)
    
    # Top-5 accuracy
    top5_predictions = np.argsort(predictions, axis=1)[:, -5:]
    top5_accuracy = np.mean([true_classes[i] in top5_predictions[i] for i in range(len(true_classes))])
    
    print(f"\n📊 Overall Performance Metrics:")
    print(f"  Top-1 Accuracy: {accuracy:.4f}")
    print(f"  Top-5 Accuracy: {top5_accuracy:.4f}")
    
    # Detailed classification report
    print("\n📋 Detailed Classification Report:")
    class_names = [index_to_class[i] for i in range(num_classes)]
    report = classification_report(
        true_classes, predicted_classes,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
    print(report)
    
    # Save comprehensive report
    with open('models/comprehensive_evaluation_report.txt', 'w') as f:
        f.write("Professional Candlestick Pattern Recognition - Comprehensive Evaluation\n")
        f.write("="*80 + "\n\n")
        f.write(f"Model: Professional CNN with Class Balancing\n")
        f.write(f"Dataset: Multi-Stock Pattern Dataset\n")
        f.write(f"Evaluation Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("Performance Metrics:\n")
        f.write(f"  Top-1 Accuracy: {accuracy:.4f}\n")
        f.write(f"  Top-5 Accuracy: {top5_accuracy:.4f}\n")
        f.write(f"  Total Classes: {num_classes}\n")
        f.write(f"  Evaluation Samples: {len(true_classes)}\n\n")
        
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\n")
    
    # Generate comprehensive visualizations
    create_comprehensive_evaluation_plots(
        true_classes, predicted_classes, predictions, 
        class_names, accuracy, top5_accuracy)
    
    # Pattern-specific analysis
    pattern_analysis = analyze_pattern_performance(
        true_classes, predicted_classes, class_names, val_generator.filenames)
    
    # Save pattern analysis
    with open('models/pattern_performance_analysis.txt', 'w') as f:
        f.write("Pattern-Specific Performance Analysis\n")
        f.write("="*50 + "\n\n")
        
        for pattern, metrics in pattern_analysis.items():
            f.write(f"{pattern}:\n")
            f.write(f"  Samples: {metrics['samples']}\n")
            f.write(f"  Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"  Precision: {metrics['precision']:.4f}\n")
            f.write(f"  Recall: {metrics['recall']:.4f}\n")
            f.write(f"  F1-Score: {metrics['f1']:.4f}\n\n")
    
    print(f"\n✅ Comprehensive Model Evaluation Completed!")
    print(f"📁 Results saved to:")
    print(f"  - models/comprehensive_evaluation_report.txt")
    print(f"  - models/pattern_performance_analysis.txt")
    print(f"  - models/evaluation_visualizations.png")
    print(f"  - models/confusion_matrix_detailed.png")
    
    return {
        'accuracy': accuracy,
        'top5_accuracy': top5_accuracy,
        'class_names': class_names,
        'pattern_analysis': pattern_analysis
    }

def create_comprehensive_evaluation_plots(true_classes, predicted_classes, predictions, 
                                        class_names, accuracy, top5_accuracy):
    """Create comprehensive evaluation visualization plots"""
    
    # Calculate confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    
    # Create comprehensive plot
    plt.figure(figsize=(20, 15))
    
    # 1. Confusion Matrix Heatmap
    plt.subplot(2, 3, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'shrink': 0.8})
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # 2. Per-Class Accuracy Bar Plot
    plt.subplot(2, 3, 2)
    per_class_accuracy = []
    for i in range(len(class_names)):
        if np.sum(cm[i, :]) > 0:
            acc = cm[i, i] / np.sum(cm[i, :])
        else:
            acc = 0
        per_class_accuracy.append(acc)
    
    bars = plt.bar(range(len(class_names)), per_class_accuracy, 
                   color='skyblue', edgecolor='navy', alpha=0.7)
    plt.title('Per-Class Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Pattern Classes')
    plt.ylabel('Accuracy')
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha='right')
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for bar, acc in zip(bars, per_class_accuracy):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom', fontsize=8)
    
    # 3. Class Distribution
    plt.subplot(2, 3, 3)
    class_counts = [np.sum(cm[i, :]) for i in range(len(class_names))]
    plt.pie(class_counts, labels=class_names, autopct='%1.1f%%', startangle=90)
    plt.title('Class Distribution in Test Set', fontsize=14, fontweight='bold')
    
    # 4. Prediction Confidence Distribution
    plt.subplot(2, 3, 4)
    max_confidences = np.max(predictions, axis=1)
    plt.hist(max_confidences, bins=30, alpha=0.7, color='green', edgecolor='black')
    plt.axvline(np.mean(max_confidences), color='red', linestyle='--', 
                label=f'Mean: {np.mean(max_confidences):.3f}')
    plt.title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Maximum Prediction Confidence')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Top-5 vs Top-1 Accuracy Comparison
    plt.subplot(2, 3, 5)
    metrics = ['Top-1 Accuracy', 'Top-5 Accuracy']
    values = [accuracy, top5_accuracy]
    colors = ['#FF6B6B', '#4ECDC4']
    
    bars = plt.bar(metrics, values, color=colors, alpha=0.8, edgecolor='black')
    plt.title('Accuracy Metrics Comparison', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    
    # Add value labels
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # 6. Model Performance Summary
    plt.subplot(2, 3, 6)
    summary_text = f"""
    MODEL PERFORMANCE SUMMARY
    
    📊 Accuracy Metrics:
    • Top-1 Accuracy: {accuracy:.4f}
    • Top-5 Accuracy: {top5_accuracy:.4f}
    
    📈 Dataset Statistics:
    • Total Classes: {len(class_names)}
    • Test Samples: {len(true_classes)}
    • Avg. Confidence: {np.mean(max_confidences):.3f}
    
    🎯 Best Performing Classes:
    • {class_names[np.argmax(per_class_accuracy)]}: {max(per_class_accuracy):.3f}
    
    📉 Challenging Classes:
    • {class_names[np.argmin(per_class_accuracy)]}: {min(per_class_accuracy):.3f}
    """
    
    plt.text(0.05, 0.95, summary_text, fontsize=10, verticalalignment='top',
             transform=plt.gca().transAxes, 
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('models/evaluation_visualizations.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create detailed confusion matrix plot
    plt.figure(figsize=(15, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                square=True, linewidths=0.5)
    plt.title('Detailed Confusion Matrix - Professional Pattern Recognition', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Predicted Pattern Class', fontsize=12)
    plt.ylabel('True Pattern Class', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('models/confusion_matrix_detailed.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_pattern_performance(true_classes, predicted_classes, class_names, filenames):
    """Analyze performance for each pattern individually"""
    
    pattern_analysis = {}
    
    for i, class_name in enumerate(class_names):
        # Get indices for this class
        true_class_indices = np.where(true_classes == i)[0]
        
        if len(true_class_indices) == 0:
            continue
        
        # Calculate metrics for this class
        true_positives = np.sum((true_classes == i) & (predicted_classes == i))
        false_positives = np.sum((true_classes != i) & (predicted_classes == i))
        false_negatives = np.sum((true_classes == i) & (predicted_classes != i))
        
        # Calculate precision, recall, f1
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = true_positives / len(true_class_indices) if len(true_class_indices) > 0 else 0
        
        pattern_analysis[class_name] = {
            'samples': len(true_class_indices),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives
        }
    
    return pattern_analysis

if __name__ == '__main__':
    results = evaluate_professional_model()
