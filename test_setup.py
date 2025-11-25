# Test script to verify all libraries work
print("Testing Python environment for CNN project...")

try:
    import pandas as pd
    print("✅ pandas imported successfully")
    
    import numpy as np
    print("✅ numpy imported successfully")
    
    import tensorflow as tf
    print(f"✅ tensorflow imported successfully - Version: {tf.__version__}")
    
    import matplotlib.pyplot as plt
    print("✅ matplotlib imported successfully")
    
    import mplfinance as mpf
    print("✅ mplfinance imported successfully")
    
    import talib
    print("✅ TA-Lib imported successfully")
    
    from sklearn.metrics import classification_report
    print("✅ scikit-learn imported successfully")
    
    print("\n🎉 ALL LIBRARIES INSTALLED CORRECTLY!")
    
    # Test loading your data
    print("\n📊 Testing data loading...")
    
    # Try to load INFY data
    df = pd.read_csv('data/NSE_INFY, 15Min.csv')
    print(f"✅ INFY data loaded: {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
    print(f"First few rows:")
    print(df.head(2))
    
    print("\n🚀 READY TO START THE PROJECT!")
    
except ImportError as e:
    print(f"❌ Missing library: {e}")
    print("Please install the missing library and try again.")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("Check if your data file path is correct.")
