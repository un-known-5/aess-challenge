import argparse
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import warnings

# We need the same text-joining function from training
from feature_engineering import join_text_fields, TEXT_COLS

# Suppress TensorFlow/Keras warnings
warnings.filterwarnings("ignore", category=UserWarning)
tf.get_logger().setLevel('ERROR')

def main(args):
    print("=== TinyML Inference ===")
    
    # 1. Load the trained Keras model
    print(f"Loading model from {args.model}...")
    model = tf.keras.models.load_model(args.model)
    # Get the model's expected input length (e.g., 64)
    SEQUENCE_LENGTH = model.input_shape[1]

    # 2. Load the vocabulary
    print(f"Loading vocabulary from {args.vocab}...")
    with open(args.vocab, 'r', encoding='utf-8') as f:
        vocab = json.load(f)

    # 3. Load the label map
    print(f"Loading label map from {args.labels}...")
    with open(args.labels, 'r', encoding='utf-8') as f:
        label_map = json.load(f)
    # We need to flip the map to go from index -> label
    # e.g., { "EPS_POWER": 5 } -> { 5: "EPS_POWER" }
    idx_to_label = {v: k for k, v in label_map.items()}

    # 4. Load the recommended action policy
    print(f"Loading policy from {args.policy}...")
    with open(args.policy, 'r', encoding='utf-8') as f:
        policy = json.load(f)

    # 5. Load the input JSON sample
    print(f"Loading sample from {args.json}...")
    with open(args.json, 'r', encoding='utf-8') as f:
        sample = json.load(f)
    
    print("\nInput sample:")
    print(f"  {sample}")

    # 6. --- Pre-processing ---
    # We must follow the *exact* same steps as training
    
    # a) Put the single sample into a DataFrame
    #    (This is what join_text_fields expects)
    df = pd.DataFrame([sample])
    
    # b) Join the text fields
    df_joined = join_text_fields(df)
    
    # c) Get the single joined text string
    text_input = df_joined["TEXT_JOINED"].to_numpy()
    print(f"\nJoined text for vectorizing:")
    print(f"  '{text_input[0]}'")
    
    # d) Create the vectorizer tool
    text_vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=len(vocab),
        output_mode='int',
        output_sequence_length=SEQUENCE_LENGTH,
        vocabulary=vocab
    )
    
    # e) Convert the text to a number vector
    vector_input = text_vectorizer(text_input)
    print(f"\nInput vector (first 10 tokens):")
    print(f"  {vector_input.numpy()[0, :10]}...")

    # 7. --- Run Inference ---
    # model.predict() expects a batch, so we pass our 1 sample
    predictions = model.predict(vector_input, verbose=0)
    
    # Get the single prediction from the batch
    pred_row = predictions[0]
    
    # Find the index with the highest probability
    predicted_index = np.argmax(pred_row)
    confidence = pred_row[predicted_index]

    # 8. --- Show Results ---
    # a) Look up the label name from the index
    predicted_label = idx_to_label[predicted_index]
    
    # b) Look up the action from the label
    action = policy.get(predicted_label, "(no action found)")
    
    print("\n--- PREDICTION ---")
    print(f"  Predicted FailureLabel: {predicted_label}")
    print(f"  Confidence: {confidence:.2%}")
    print(f"  Recommended Action: {action}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run TinyML inference on a JSON sample")
    p.add_argument("--model", required=True, help="Path to the trained .h5 model")
    p.add_argument("--labels", required=True, help="Path to the label_map.json")
    p.add_argument("--vocab", required=True, help="Path to the vocabulary.json")
    p.add_argument("--policy", required=True, help="Path to the policy.json")
    p.add_argument("--json", required=True, help="Path to the input sample.json")
    main(p.parse_args())