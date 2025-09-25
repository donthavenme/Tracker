# Step-by-Step Installation Guide

## Prerequisites
- Windows 10/11 computer
- Webcam or built-in camera
- Internet connection for downloading packages

## Step 1: Install Python
1. Go to [python.org](https://www.python.org/downloads/)
2. Download Python 3.8 or higher (latest version recommended)
3. **IMPORTANT**: During installation, check "Add Python to PATH"
4. Click "Install Now"
5. Verify installation by opening Command Prompt and typing:
   ```
   python --version
   ```

## Step 2: Install pip (if not already installed)
1. Open Command Prompt as Administrator
2. Run this command:
   ```
   python -m ensurepip --upgrade
   ```

## Step 3: Install Required Packages
1. Open Command Prompt
2. Navigate to your project folder:
   ```
   cd "C:\Users\MARYGRACETORRIGUE\Desktop\New folder"
   ```
3. Install the required packages:
   ```
   pip install opencv-python==4.8.1.78
   pip install mediapipe==0.10.7
   pip install numpy==1.24.3
   ```

   **OR** install all at once:
   ```
   pip install -r requirements.txt
   ```

## Step 4: Verify Installation
1. Test if packages are installed correctly:
   ```
   python -c "import cv2; import mediapipe; import numpy; print('All packages installed successfully!')"
   ```

## Step 5: Run the Hair Tracker
1. Make sure your webcam is connected and working
2. Run the program:
   ```
   python main.py
   ```

## Troubleshooting

### If you get "pip is not recognized":
1. Try using `python -m pip` instead of `pip`
2. Or reinstall Python with "Add to PATH" checked

### If you get permission errors:
1. Run Command Prompt as Administrator
2. Or use: `pip install --user package_name`

### If webcam doesn't work:
1. Check if webcam is enabled in Windows settings
2. Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` in the code
3. Make sure no other applications are using the webcam

### If MediaPipe installation fails:
1. Try: `pip install --upgrade pip`
2. Then: `pip install mediapipe`

## Quick Test
After installation, you can test if everything works by running this simple test:
```python
import cv2
import mediapipe as mp
print("Installation successful!")
```

## System Requirements
- **RAM**: At least 4GB (8GB recommended)
- **CPU**: Any modern processor
- **Camera**: Built-in webcam or USB camera
- **Python**: Version 3.7 or higher
- **Operating System**: Windows 10/11
