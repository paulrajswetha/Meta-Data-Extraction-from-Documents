import os
import sys

# Add the project root to the Python path so we can import from src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.prediction import run_test_predictions

def main():
    print("========================================")
    print("AGREEMENT METADATA EXTRACTION PIPELINE")
    print("========================================")
    
    print("\nStarting test set prediction pipeline...")
    run_test_predictions()
    
    print("\nPipeline complete.")

if __name__ == "__main__":
    main()