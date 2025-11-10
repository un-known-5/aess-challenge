import argparse
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os

# --- (Functions from your old project we can reuse) ---
from feature_engineering import join_text_fields
# ---------------------------------------------------

# 1. Define constants
VOCAB_SIZE = 2000
SEQUENCE_LENGTH = 64
# Increased dimensions for better accuracy
EMBEDDING_DIM = 32

# --- (Function from your old train.py to fix the error) ---
def ensure_min_samples(df: pd.DataFrame, label_col: str = "CoarseLabel", min_per_label: int = 2) -> pd.DataFrame:
    """
    Ensure each label appears at least `min_per_label` times by simple duplication.
    """
    counts = df[label_col].value_counts()
    rare_labels = counts[counts < min_per_label].index.tolist()
    if rare_labels:
        print(f"\n[INFO] Upsampling rare labels to have at least "
              f"{min_per_label} samples: {rare_labels}")
        add_rows = []
        for lab in rare_labels:
            rows_lab = df[df[label_col] == lab]
            need = min_per_label - len(rows_lab)
            dup = rows_lab.sample(n=need, replace=True, random_state=42)
            add_rows.append(dup)
        if add_rows:
            df = pd.concat([df] + add_rows, ignore_index=True)
            print(f"[INFO] New total rows after upsampling: {len(df)}")
    return df
# ----------------------------------------------------------


# 2. Function to build the model
#    !!! THIS IS THE BIG CHANGE !!!
#    The model no longer takes STRINGs. It takes integer vectors.
def build_model(num_classes):
    """
    Builds the Keras model.
    Input shape is now (SEQUENCE_LENGTH,)
    """
    print(f"Building model with {num_classes} classes...")

    # Define the model input
    # It now expects a vector of integers of length SEQUENCE_LENGTH
    vector_input = tf.keras.Input(
        shape=(SEQUENCE_LENGTH,), dtype=tf.int64, name='vector_input'
    )

    # --- This is the Text Processing part ---
    # 1. Turn the integer tokens into dense vectors (Embedding)
    #    (The TextVectorization layer is now GONE from the model)
    x = tf.keras.layers.Embedding(VOCAB_SIZE, 64)(vector_input)
    # 2. Pool the vectors into one
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    
    # --- This is the Classifier part ---
    # 3. A standard neural network classifier (made slightly bigger)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    output = tf.keras.layers.Dense(num_classes, activation='softmax', name='output')(x)

    # 4. Create the model
    model = tf.keras.Model(inputs=vector_input, outputs=output)

    # 5. Compile the model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# 3. Main training function
def main(args):
    # 1) Load CSV
    df = pd.read_csv(args.csv)
    print(f"Loaded {len(df)} rows from {args.csv}")

    df = ensure_min_samples(df, label_col="CoarseLabel", min_per_label=2)
    df = join_text_fields(df)

    # 2) Build X, y
    X = df["TEXT_JOINED"]
    y = df["CoarseLabel"]

    # 3) Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    num_classes = len(label_encoder.classes_)

    # 4) Train/test split (on the RAW TEXT)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"Training with {len(X_train_text)} samples, testing with {len(X_test_text)} samples.")

    # 5) Create and adapt the TextVectorization layer
    #    We create this as a *separate, pre-processing tool*
    text_vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=VOCAB_SIZE,
        output_mode='int',
        output_sequence_length=SEQUENCE_LENGTH
    )
    print("Adapting TextVectorization layer to training text...")
    text_vectorizer.adapt(X_train_text.to_numpy())
    
    # 6) !!! NEW STEP: Manually preprocess the text !!!
    #    We use the vectorizer tool to turn our text into numbers
    print("Vectorizing training and testing text...")
    X_train_vec = text_vectorizer(X_train_text.to_numpy())
    X_test_vec = text_vectorizer(X_test_text.to_numpy())
    
    print(f"Example text: '{X_train_text.iloc[0]}'")
    print(f"Example vector: {X_train_vec[0].numpy()}")

    # 7) Build and train the MODEL
    #    (Note: We pass in the *vectorized* data now)
    model = build_model(num_classes)
    model.summary()
    
    print("\nStarting model training...")
    model.fit(
        X_train_vec,  # <-- We use the integer vectors
        y_train,
        epochs=args.epochs,
        validation_data=(X_test_vec, y_test), # <-- We use the integer vectors
        batch_size=16
    )

    # 8) Save the trained Keras model
    model.save(args.out_model)
    print(f"\n[OK] Saved Keras model to {args.out_model}")

    # 9) Save the label map
    labels = label_encoder.classes_.tolist()
    label_map = {lab: int(i) for i, lab in enumerate(labels)}
    with open(args.labels, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved label map to {args.labels}")
    
    # 10) !!! NEW STEP: Save the vocabulary !!!
    #     This file is CRITICAL for your C++ code
    vocab = text_vectorizer.get_vocabulary()
    vocab_path = os.path.join(os.path.dirname(args.labels), "vocabulary.json")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved vocabulary file to {vocab_path}")
    
    print("\n--- Training Complete ---")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Path to failures_coarse.csv")
    p.add_argument("--labels", required=True, help="Path to save models/label_map.json")
    p.add_argument("--out_model", required=True, help="Path to save the model file (e.g., model.h5)")
    # Increased default epochs for better accuracy
    p.add_argument("--epochs", type=int, default=50, help="Number of epochs to train for")
    main(p.parse_args())