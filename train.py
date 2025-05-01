import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import xml.etree.ElementTree as ET
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

# Paths
ANNOTATIONS_PATH = 'D:/university/semester 8/deep learning/assignment2/q3/dataset/archive (1)/annotations'
IMAGES_PATH = 'D:/university/semester 8/deep learning/assignment2/q3/dataset/archive (1)/images'

# Parse annotations to create a dataframe with image paths and mask labels
def parse_annotations():
    data = []
    for xml_file in os.listdir(ANNOTATIONS_PATH):
        if xml_file.endswith('.xml'):
            xml_path = os.path.join(ANNOTATIONS_PATH, xml_file)
            img_file = xml_file.replace('.xml', '.png')
            img_path = os.path.join(IMAGES_PATH, img_file)
            
            if not os.path.exists(img_path):
                continue
                
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            for obj in root.findall('./object'):
                name = obj.find('name').text
                xmin = int(obj.find('./bndbox/xmin').text)
                ymin = int(obj.find('./bndbox/ymin').text)
                xmax = int(obj.find('./bndbox/xmax').text)
                ymax = int(obj.find('./bndbox/ymax').text)
                
                data.append({
                    'image_path': img_path,
                    'class': name,
                    'xmin': xmin,
                    'ymin': ymin,
                    'xmax': xmax,
                    'ymax': ymax
                })
    
    return pd.DataFrame(data)

# Create dataset
df = parse_annotations()

# Check class distribution
class_distribution = df['class'].value_counts()
print("Class distribution:", class_distribution)

# Split data into train, validation, and test sets
train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['class'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['class'], random_state=42)

# Data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

# Function to preprocess and crop face regions
def preprocess_image(img_path, bndbox, target_size=(224, 224)):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Crop face region
    xmin, ymin, xmax, ymax = bndbox
    face = img[ymin:ymax, xmin:xmax]
    
    # Resize
    face = cv2.resize(face, target_size)
    
    return face



from tensorflow.keras.applications import MobileNetV2, ResNet50, EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Define class mapping
class_map = {
    'with_mask': 0,
    'without_mask': 1,
    'mask_weared_incorrect': 2
}

# Prepare dataset generators
def create_dataset(df, datagen, batch_size=32, target_size=(224, 224)):
    X = []
    y = []
    
    for _, row in df.iterrows():
        img_path = row['image_path']
        bndbox = (row['xmin'], row['ymin'], row['xmax'], row['ymax'])
        face = preprocess_image(img_path, bndbox, target_size)
        
        X.append(face)
        y.append(class_map[row['class']])
    
    X = np.array(X) / 255.0
    y = np.array(y)
    
    return datagen.flow(X, y, batch_size=batch_size)

# Create generators
train_gen = create_dataset(train_df, train_datagen)
val_gen = create_dataset(val_df, val_test_datagen)
test_gen = create_dataset(test_df, val_test_datagen)

# Function to create models with different architectures
def create_model(base_model_name, trainable=False):
    if base_model_name == 'MobileNetV2':
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    elif base_model_name == 'ResNet50':
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    elif base_model_name == 'EfficientNetB0':
        base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    else:
        raise ValueError("Unsupported model type")
    
    # Freeze base model
    base_model.trainable = trainable
    
    # If partially trainable, unfreeze top layers
    if trainable:
        # For MobileNetV2, unfreeze the top 23 layers
        if base_model_name == 'MobileNetV2':
            for layer in base_model.layers[:-23]:
                layer.trainable = False
        # For ResNet50, unfreeze the top 5 blocks
        elif base_model_name == 'ResNet50':
            for layer in base_model.layers[:-50]:
                layer.trainable = False
        # For EfficientNetB0, unfreeze the top 30 layers
        elif base_model_name == 'EfficientNetB0':
            for layer in base_model.layers[:-30]:
                layer.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(3, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Train models with different architectures
model_names = ['MobileNetV2', 'ResNet50', 'EfficientNetB0']
results = {}

for model_name in model_names:
    # First approach: Feature extraction (frozen base model)
    print(f"Training {model_name} as feature extractor...")
    model_fe = create_model(model_name, trainable=False)
    
    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.1, patience=3)
    ]
    
    history_fe = model_fe.fit(
        train_gen,
        epochs=20,
        validation_data=val_gen,
        callbacks=callbacks
    )
    
    # Second approach: Fine-tuning (unfreeze top layers)
    print(f"Fine-tuning {model_name}...")
    model_ft = create_model(model_name, trainable=True)
    
    history_ft = model_ft.fit(
        train_gen,
        epochs=20,
        validation_data=val_gen,
        callbacks=callbacks
    )
    
    results[f"{model_name}_feature_extractor"] = {
        'model': model_fe,
        'history': history_fe
    }
    
    results[f"{model_name}_fine_tuned"] = {
        'model': model_ft,
        'history': history_ft
    }
    
    
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Function to plot training history
def plot_history(history, title):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy
    ax1.plot(history.history['accuracy'])
    ax1.plot(history.history['val_accuracy'])
    ax1.set_title(f'{title} - Accuracy')
    ax1.set_ylabel('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.legend(['Train', 'Validation'], loc='lower right')
    
    # Loss
    ax2.plot(history.history['loss'])
    ax2.plot(history.history['val_loss'])
    ax2.set_title(f'{title} - Loss')
    ax2.set_ylabel('Loss')
    ax2.set_xlabel('Epoch')
    ax2.legend(['Train', 'Validation'], loc='upper right')
    
    plt.tight_layout()
    plt.show()

# Evaluate and visualize results for all models
for name, result in results.items():
    print(f"\nEvaluating {name}...")
    model = result['model']
    history = result['history']
    
    # Plot training history
    plot_history(history, name)
    
    # Evaluate on test set
    test_loss, test_acc = model.evaluate(test_gen)
    print(f"Test accuracy: {test_acc:.4f}")
    
    # Predictions
    predictions = model.predict(test_gen)
    y_pred = np.argmax(predictions, axis=1)
    test_labels = []
    for i in range(len(test_gen)):
        _, batch_labels = test_gen[i]
        test_labels.extend(batch_labels)
    y_true = np.array(test_labels[:len(y_pred)])
    
    # Classification report
    class_names = ['with_mask', 'without_mask', 'mask_weared_incorrect']
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()

# Find the best model based on validation accuracy
best_model_name = max(results.keys(), key=lambda k: max(results[k]['history'].history['val_accuracy']))
best_model = results[best_model_name]['model']
print(f"\nBest model: {best_model_name}")

# Save the best model
best_model.save('face_mask_detection_model.h5')



