# Fix PATH Warnings - Installation Solutions

## Current Issue
You're getting warnings because Python scripts are installed in a directory that's not in your system PATH. This happens with Microsoft Store Python installations.

## Solution 1: Add Scripts Directory to PATH (Recommended)

### Step 1: Find Your Python Scripts Directory
The warning shows your scripts are in:
```
C:\Users\MARYGRACETORRIGUE\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\LocalCache\local-packages\Python311\Scripts
```

### Step 2: Add to PATH
1. Press `Windows + R`, type `sysdm.cpl`, press Enter
2. Click "Environment Variables"
3. Under "User variables", find and select "Path"
4. Click "Edit"
5. Click "New"
6. Add this path:
   ```
   C:\Users\MARYGRACETORRIGUE\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\LocalCache\local-packages\Python311\Scripts
   ```
7. Click "OK" on all dialogs
8. **Restart Command Prompt** for changes to take effect

## Solution 2: Use Python Module Installation (Quick Fix)

Instead of using `pip install`, use Python module installation:

```bash
python -m pip install opencv-python==4.8.1.78
python -m pip install mediapipe==0.10.7
python -m pip install numpy==1.24.3
```

## Solution 3: Suppress Warnings (Temporary Fix)

If you just want to suppress the warnings:

```bash
pip install --no-warn-script-location opencv-python==4.8.1.78
pip install --no-warn-script-location mediapipe==0.10.7
pip install --no-warn-script-location numpy==1.24.3
```

## Solution 4: Install Python from Official Website (Best Long-term)

If you want to avoid these issues completely:

1. Uninstall Microsoft Store Python
2. Download Python from [python.org](https://www.python.org/downloads/)
3. During installation, check "Add Python to PATH"
4. This will install Python in a standard location

## Verify Installation

After fixing PATH or using alternative methods, test:

```bash
python -c "import cv2; import mediapipe; import numpy; print('All packages working!')"
```

## Run the Hair Tracker

Once packages are installed (regardless of warnings):

```bash
python main.py
```

## Note About Warnings
- These warnings don't prevent the packages from working
- They just mean some command-line tools might not be directly accessible
- Your Python code will still work perfectly
- The hair tracker will run normally
