# Face Detection using Haar Cascades with OpenCV and Matplotlib

## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 

### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows

## Program :
### Developed by : Rishikesh S
### Register Number : 212225240118
```
# Import libraries, load the image and Haar cascade classifiers
import cv2
import matplotlib.pyplot as plt
from IPython.display import clear_output

img = cv2.imread('man.jpg')
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
```

```
# Extract the ROI (central region) using NumPy slicing
h, w = rgb.shape[:2]
roi = rgb[h // 4: 3 * h // 4, w // 4: 3 * w // 4]

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
for a, im, t in zip(ax, (rgb, roi), ('Original', 'ROI')):
    a.imshow(im); a.set_title(t); a.axis('off')
plt.show()
```

```
# Detect faces in the static image using Haar Cascade
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
face_img = rgb.copy()
for (x, y, fw, fh) in faces:
    cv2.rectangle(face_img, (x, y), (x + fw, y + fh), (255, 0, 0), 2)

plt.figure(figsize=(8, 8)); plt.imshow(face_img); plt.title(f'Faces detected: {len(faces)}'); plt.axis('off'); plt.show()
```

```
# Detect eyes inside each detected face region
eye_img = rgb.copy()
for (x, y, fw, fh) in faces:
    cv2.rectangle(eye_img, (x, y), (x + fw, y + fh), (255, 0, 0), 2)
    for (ex, ey, ew, eh) in eye_cascade.detectMultiScale(gray[y:y + fh, x:x + fw], 1.1, 10):
        cv2.rectangle(eye_img, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (0, 255, 0), 2)

plt.figure(figsize=(8, 8)); plt.imshow(eye_img); plt.title('Face and eye detection'); plt.axis('off'); plt.show()
```

```
# Real-time webcam face detection with labels displayed via Matplotlib (interrupt the kernel to stop)
cap = cv2.VideoCapture(0)
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        faces = face_cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 5)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, 'Face', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        clear_output(wait=True)
        plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)); plt.axis('off')
        if len(faces) > 0:
            cv2.imwrite('capture.jpg', frame)
            plt.title('Face detected - saved as capture.jpg'); plt.show()
            break
        plt.show()
except KeyboardInterrupt:
    pass
finally:
    cap.release()
```
## Output :

### INPUT IMAGES :

<img width="948" height="1260" alt="image" src="https://github.com/user-attachments/assets/5821ecef-50b8-4d28-9535-499c0f3bb69b" />


## ROI :

<img width="966" height="1287" alt="image" src="https://github.com/user-attachments/assets/79fc1bd7-c91c-4b4f-b288-55ddbdfc7d80" />


### FACE DETECTION :

<img width="1176" height="1566" alt="image" src="https://github.com/user-attachments/assets/be54856e-42d2-4b42-b15a-9713ebcebf90" />


### EYE DETECTION :

<img width="1170" height="1575" alt="image" src="https://github.com/user-attachments/assets/7388a32d-c3ba-444c-bd12-77e1029816e5" />


### LIVE CAMERA FACE DETECTION : 

<img width="1230" height="978" alt="image" src="https://github.com/user-attachments/assets/f4588045-d206-4f5b-ae28-c6ddce4bbbaa" />


### Result :
Thus, to write a Python program using OpenCV to perform image manipulations for the given objectives is executed sucessfully.
