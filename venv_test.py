import sys
print(f"Python path: {sys.executable}")
print("Testing libraries in venv...")

try:
    import pandas
    print("✅ pandas OK")
except:
    print("❌ pandas missing")

try:
    import numpy
    print("✅ numpy OK")
except:
    print("❌ numpy missing")

try:
    import tensorflow
    print("✅ tensorflow OK")
except:
    print("❌ tensorflow missing")

try:
    import matplotlib
    print("✅ matplotlib OK")
except:
    print("❌ matplotlib missing")

try:
    import mplfinance
    print("✅ mplfinance OK")
except:
    print("❌ mplfinance missing")

try:
    import talib
    print("✅ TA-Lib OK")
except:
    print("❌ TA-Lib missing")

print("✅ Virtual environment test complete!")
