import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import os
import sys

# Add src to path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'backend/src'))

from preprocessing import EventProfiler

def test_pipeline():
    print("Testing Backend Logic independently...")
    
    # Paths
    base_dir = os.path.dirname(__file__)
    data_dir = os.path.join(base_dir, 'backend/data')
    csv_path = os.path.join(base_dir, 'valid_test.csv')
    
    # 1. Load State
    print(f"Loading state from: {data_dir}")
    try:
        with open(os.path.join(data_dir, 'profiler_state.pkl'), 'rb') as f:
            profiler_state = pickle.load(f)
        print("Profiler state loaded.")
    except Exception as e:
        print(f"FAILED to load profiler state: {e}")
        return

    # 2. Load Models
    try:
        model_fcnn = tf.keras.models.load_model(os.path.join(data_dir, 'model_fcnn.h5'))
        print("Models loaded.")
    except Exception as e:
        print(f"FAILED to load models: {e}")
        return

    # 3. Process CSV
    print(f"Reading CSV from: {csv_path}")
    try:
        df = pd.read_csv(csv_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    except Exception as e:
        print(f"FAILED to read CSV: {e}")
        return

    # 4. Run Profiler
    try:
        profiler = EventProfiler(window_size_min=10, slide_interval_sec=60)
        profiler.basepoints = profiler_state['basepoints']
        profiler.event_columns = profiler_state['event_columns']
        
        aggregated_df = profiler.aggregate_events(df)
        print(f"Aggregated shape: {aggregated_df.shape}")
        
        if aggregated_df.empty:
            print("Aggregated DF is empty!")
            return

        tfidf_df = profiler.calculate_tfidf(aggregated_df)
        print(f"TFIDF shape: {tfidf_df.shape}")
        
        X, y = profiler.transform_to_profile(tfidf_df)
        print(f"Profile X shape: {X.shape}")
        
        # 5. Predict
        preds = model_fcnn.predict(X)
        print("Prediction successful.")
        print(preds[:2])
        
    except Exception as e:
        print(f"FAILED during processing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pipeline()
