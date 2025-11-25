import os
import pandas as pd
import numpy as np
import talib
import mplfinance as mpf
import matplotlib.pyplot as plt
import cv2
from collections import defaultdict
import io

# YOLO class mapping - same as before
PATTERN_CLASSES = {
    'CDLENGULFING': 0,
    'CDLDOJI': 1,
    'CDLHAMMER': 2,
    'CDLSHOOTINGSTAR': 3,
    'CDLMORNINGSTAR': 4,
    'CDLEVENINGSTAR': 5,
    'CDLDRAGONFLYDOJI': 6,
    'CDLGRAVESTONEDOJI': 7,
    'CDL3WHITESOLDIERS': 8,
    'CDL3BLACKCROWS': 9,
    'CDLHARAMI': 10,
    'CDLPIERCING': 11,
    'CDLDARKCLOUDCOVER': 12,
    'CDLHANGINGMAN': 13,
    'CDLINVERTEDHAMMER': 14,
    'CDLSPINNINGTOP': 15,
    'CDL3OUTSIDE': 16,
    'CDL3INSIDE': 17
}

def detect_multiple_patterns_in_window(window):
    """Detect ALL patterns in a window - YOLO style multi-pattern detection"""
    
    pattern_functions = {
        'CDLENGULFING': talib.CDLENGULFING,
        'CDLDOJI': talib.CDLDOJI,
        'CDLHAMMER': talib.CDLHAMMER,
        'CDLSHOOTINGSTAR': talib.CDLSHOOTINGSTAR,
        'CDLMORNINGSTAR': talib.CDLMORNINGSTAR,
        'CDLEVENINGSTAR': talib.CDLEVENINGSTAR,
        'CDLDRAGONFLYDOJI': talib.CDLDRAGONFLYDOJI,
        'CDLGRAVESTONEDOJI': talib.CDLGRAVESTONEDOJI,
        'CDL3WHITESOLDIERS': talib.CDL3WHITESOLDIERS,
        'CDL3BLACKCROWS': talib.CDL3BLACKCROWS,
        'CDLHARAMI': talib.CDLHARAMI,
        'CDLPIERCING': talib.CDLPIERCING,
        'CDLDARKCLOUDCOVER': talib.CDLDARKCLOUDCOVER,
        'CDLHANGINGMAN': talib.CDLHANGINGMAN,
        'CDLINVERTEDHAMMER': talib.CDLINVERTEDHAMMER,
        'CDLSPINNINGTOP': talib.CDLSPINNINGTOP,
        'CDL3OUTSIDE': talib.CDL3OUTSIDE,
        'CDL3INSIDE': talib.CDL3INSIDE
    }
    
    detected_patterns = []
    
    for pattern_name, pattern_func in pattern_functions.items():
        try:
            result = pattern_func(window['open'], window['high'], window['low'], window['close'])
            
            for idx, val in enumerate(result):
                if val != 0:
                    detected_patterns.append({
                        'name': pattern_name,
                        'class_id': PATTERN_CLASSES[pattern_name],
                        'candle_idx': idx,
                        'strength': abs(val),
                        'start_candle': max(0, idx-1),
                        'end_candle': min(len(window)-1, idx+1)
                    })
                    
        except Exception as e:
            continue
    
    return detected_patterns

def calculate_yolo_bbox(pattern, window, img_width, img_height):
    """Calculate YOLO format bounding box"""
    
    start_candle = pattern['start_candle']
    end_candle = pattern['end_candle']
    
    num_candles = len(window)
    candle_width = img_width / num_candles
    
    x_start = start_candle * candle_width
    x_end = (end_candle + 1) * candle_width
    
    pattern_high = window['high'].iloc[start_candle:end_candle+1].max()
    pattern_low = window['low'].iloc[start_candle:end_candle+1].min()
    
    window_high = window['high'].max()
    window_low = window['low'].min()
    price_range = window_high - window_low
    
    if price_range > 0:
        y_top = img_height * (1 - (pattern_high - window_low) / price_range)
        y_bottom = img_height * (1 - (pattern_low - window_low) / price_range)
    else:
        y_top = img_height * 0.2
        y_bottom = img_height * 0.8
    
    center_x = (x_start + x_end) / 2 / img_width
    center_y = (y_top + y_bottom) / 2 / img_height
    bbox_width = (x_end - x_start) / img_width
    bbox_height = abs(y_bottom - y_top) / img_height
    
    center_x = max(0, min(1, center_x))
    center_y = max(0, min(1, center_y))
    bbox_width = max(0.05, min(1, bbox_width))
    bbox_height = max(0.05, min(1, bbox_height))
    
    return center_x, center_y, bbox_width, bbox_height

def matplotlib_to_opencv_enhanced(fig, img_width=1200, img_height=900):
    """Convert matplotlib figure to OpenCV image with enhanced quality"""
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.1, dpi=200)
    buf.seek(0)
    
    img_array = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    buf.close()
    
    img_array = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    img_array = cv2.resize(img_array, (img_width, img_height))
    
    return img_array

def create_enhanced_yolo_image(window, patterns, img_path, label_path, stock_name, 
                              img_width=1200, img_height=900):
    """Create enhanced YOLO-style image with improved readability"""
    
    # Enhanced candlestick chart with better formatting
    mc = mpf.make_marketcolors(up='#00C851', down='#FF4444', edge='black')
    style = mpf.make_mpf_style(marketcolors=mc, figcolor='white', facecolor='white')
    
    # Larger figure with higher DPI
    fig, ax = mpf.plot(window, type='candle', style=style, returnfig=True, 
                       figsize=(14, 10), tight_layout=True, volume=False)
    
    # Enhanced title and labels
    ax[0].set_title(f'{stock_name} - Candlestick Pattern Analysis', 
                   fontsize=18, fontweight='bold', pad=20)
    ax[0].tick_params(labelsize=12)
    
    # Convert to enhanced image array
    img_array = matplotlib_to_opencv_enhanced(fig, img_width, img_height)
    
    # Professional color palette with high contrast
    colors = [
        (0, 255, 0),      # Bright Green
        (255, 0, 0),      # Bright Red
        (0, 100, 255),    # Bright Blue
        (255, 200, 0),    # Gold
        (255, 0, 255),    # Magenta
        (0, 255, 255),    # Cyan
        (255, 100, 0),    # Orange
        (150, 0, 255),    # Purple
        (255, 150, 150),  # Light Pink
        (100, 255, 100),  # Light Green
        (150, 75, 0),     # Brown
        (255, 50, 150),   # Hot Pink
        (50, 200, 255),   # Sky Blue
        (255, 150, 50),   # Orange Red
        (150, 255, 50),   # Lime
        (200, 100, 255),  # Lavender
        (255, 200, 100),  # Peach
        (100, 150, 255)   # Periwinkle
    ]
    
    yolo_annotations = []
    
    # Draw enhanced bounding boxes and labels
    for i, pattern in enumerate(patterns):
        center_x, center_y, bbox_width, bbox_height = calculate_yolo_bbox(
            pattern, window, img_width, img_height)
        
        yolo_annotations.append(
            f"{pattern['class_id']} {center_x:.6f} {center_y:.6f} {bbox_width:.6f} {bbox_height:.6f}")
        
        # Convert to pixel coordinates
        x_center = int(center_x * img_width)
        y_center = int(center_y * img_height)
        width = int(bbox_width * img_width)
        height = int(bbox_height * img_height)
        
        x1 = int(x_center - width/2)
        y1 = int(y_center - height/2)
        x2 = int(x_center + width/2)
        y2 = int(y_center + height/2)
        
        color = colors[pattern['class_id'] % len(colors)]
        
        # Enhanced bounding box with rounded corners effect
        cv2.rectangle(img_array, (x1, y1), (x2, y2), color, 4)
        
        # Add inner outline for better visibility
        cv2.rectangle(img_array, (x1+2, y1+2), (x2-2, y2-2), (255, 255, 255), 2)
        
        # Clean pattern name
        label = pattern['name'].replace('CDL', '').replace('3', 'Three ').replace('_', ' ')
        if label.startswith('Three'):
            label = label.replace('Three', 'Three ')
        
        # Enhanced label with larger font and better positioning
        label_font_scale = 0.8
        label_thickness = 2
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, label_font_scale, label_thickness)[0]
        
        # Semi-transparent label background with padding
        padding = 8
        label_bg_x1 = x1
        label_bg_y1 = y1 - label_size[1] - 2*padding
        label_bg_x2 = x1 + label_size[0] + 2*padding
        label_bg_y2 = y1
        
        # Create semi-transparent overlay
        overlay = img_array.copy()
        cv2.rectangle(overlay, (label_bg_x1, label_bg_y1), (label_bg_x2, label_bg_y2), color, -1)
        cv2.addWeighted(overlay, 0.8, img_array, 0.2, 0, img_array)
        
        # Enhanced label text with outline
        text_x = x1 + padding
        text_y = y1 - padding
        
        # Text outline for better readability
        cv2.putText(img_array, label, (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX, 
                   label_font_scale, (0, 0, 0), label_thickness + 2)
        cv2.putText(img_array, label, (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX, 
                   label_font_scale, (255, 255, 255), label_thickness)
        
        # Enhanced confidence score
        confidence_text = f"{pattern['strength']:.0f}%"
        conf_size = cv2.getTextSize(confidence_text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 2)[0]
        
        cv2.putText(img_array, confidence_text, (x2 - conf_size[0] - 10, y1 - 10), 
                   cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img_array, confidence_text, (x2 - conf_size[0] - 10, y1 - 10), 
                   cv2.FONT_HERSHEY_DUPLEX, 0.6, color, 2)
    
    # Enhanced header information with better styling
    header_overlay = img_array.copy()
    cv2.rectangle(header_overlay, (0, 0), (img_width, 100), (0, 0, 0), -1)
    cv2.addWeighted(header_overlay, 0.7, img_array, 0.3, 0, img_array)
    
    # Stock name and pattern count
    cv2.putText(img_array, f'{stock_name} - Multi-Pattern Detection', (20, 35), 
               cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 3)
    
    cv2.putText(img_array, f'Patterns Detected: {len(patterns)}', (20, 70), 
               cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 0), 2)
    
    # Save enhanced image
    cv2.imwrite(img_path, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
    
    # Save YOLO annotations
    with open(label_path, 'w') as f:
        for annotation in yolo_annotations:
            f.write(annotation + '\n')
    
    plt.close(fig)

def generate_enhanced_yolo_dataset():
    """Generate enhanced YOLO dataset with improved image quality"""
    
    stock_files = [
        ('data/NSE_INFY, 15Min.csv', 'INFY'),
        ('data/NSE_TCS, 15Min.csv', 'TCS'),
        ('data/NSE_HCLTECH, 15Min.csv', 'HCL'),
        ('data/NSE_WIPRO, 15Min.csv', 'WIPRO')
    ]
    
    yolo_dir = 'enhanced_yolo_dataset'
    images_dir = os.path.join(yolo_dir, 'images')
    labels_dir = os.path.join(yolo_dir, 'labels')
    
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    total_images = 0
    total_patterns = 0
    pattern_counts = defaultdict(int)
    
    print("🚀 Starting Enhanced YOLO Dataset Generation...")
    print("📸 Enhanced Features: Higher resolution, better labels, improved colors")
    
    for stock_file, stock_name in stock_files:
        try:
            df = pd.read_csv(stock_file, index_col=0, parse_dates=True)
            print(f"📊 Processing {stock_name}: {len(df)} data points")
            
            window_size = 20
            shift_size = 15
            
            for i in range(0, len(df) - window_size, shift_size):
                window = df.iloc[i:i + window_size]
                patterns = detect_multiple_patterns_in_window(window)
                
                if patterns:
                    img_filename = f"{stock_name}_{i:06d}.jpg"
                    label_filename = f"{stock_name}_{i:06d}.txt"
                    
                    img_path = os.path.join(images_dir, img_filename)
                    label_path = os.path.join(labels_dir, label_filename)
                    
                    # Create enhanced YOLO image
                    create_enhanced_yolo_image(window, patterns, img_path, label_path, stock_name)
                    
                    total_images += 1
                    total_patterns += len(patterns)
                    
                    for pattern in patterns:
                        pattern_counts[pattern['name']] += 1
                    
                    if total_images % 50 == 0:
                        print(f"  📸 Generated {total_images} enhanced images with {total_patterns} detections...")
            
        except Exception as e:
            print(f"❌ Error processing {stock_name}: {e}")
            continue
    
    # Create dataset files
    with open(os.path.join(yolo_dir, 'classes.names'), 'w') as f:
        for pattern_name, class_id in sorted(PATTERN_CLASSES.items(), key=lambda x: x[1]):
            f.write(f"{pattern_name}\n")
    
    with open(os.path.join(yolo_dir, 'data.yaml'), 'w') as f:
        f.write(f"# Enhanced Candlestick Pattern Detection Dataset\n")
        f.write(f"path: {yolo_dir}\n")
        f.write(f"train: images\n")
        f.write(f"val: images\n\n")
        f.write(f"nc: {len(PATTERN_CLASSES)}  # number of classes\n")
        f.write(f"names: {list(PATTERN_CLASSES.keys())}\n")
    
    print(f"\n✅ Enhanced YOLO Dataset Generation Complete!")
    print(f"📊 Total Images: {total_images}")
    
    if total_images > 0:
        print(f"📊 Total Pattern Detections: {total_patterns}")
        print(f"📊 Average Patterns per Image: {total_patterns/total_images:.1f}")
        
        print(f"\n📈 Pattern Distribution:")
        for pattern, count in sorted(pattern_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {pattern}: {count} detections")
    
    print(f"\n📁 Enhanced Dataset Features:")
    print(f"  ✅ Higher resolution: 1200x900 pixels")
    print(f"  ✅ Enhanced DPI: 200")
    print(f"  ✅ Better font rendering with outlines")
    print(f"  ✅ Semi-transparent label backgrounds")
    print(f"  ✅ High contrast color palette")
    print(f"  ✅ Improved bounding box styling")
    
    print(f"\n🎯 Ready for advanced YOLO training!")
    
    return total_images, total_patterns, pattern_counts

if __name__ == '__main__':
    total_imgs, total_patterns, counts = generate_enhanced_yolo_dataset()
