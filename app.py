import os
import random
import base64
import cv2
import numpy as np
import serial
from flask import Flask, render_template, Response, request, jsonify
from io import BytesIO
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.densenet import preprocess_input

app = Flask(__name__)

# -----------------------------
# LOAD EMOTION MODEL
# -----------------------------

model = tf.keras.models.load_model('model/model.DenseNet121.keras')

emotion_labels = ['surprise','fear','disgust','happy','sad','angry','neutral']

emoji_paths = {
emotion:[f'static/emojis/{emotion}/{img}' for img in os.listdir(f'static/emojis/{emotion}')]
for emotion in emotion_labels
}

# -----------------------------
# WEBCAM
# -----------------------------

camera = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(
cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# -----------------------------
# ARDUINO SERIAL
# -----------------------------

try:
    arduino = serial.Serial('COM3',9600,timeout=1)
except:
    arduino = None

# -----------------------------
# STRESS LEVEL FUNCTION
# -----------------------------

def get_stress_level(value):

    value=int(value)

    if value < 400:
        return "Relaxed 😌"
    elif value < 600:
        return "Normal 🙂"
    elif value < 750:
        return "Stressed 😟"
    else:
        return "Highly Stressed 😨"

# -----------------------------
# FACE DETECTION
# -----------------------------

def detect_and_crop_face(frame):

    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    faces=face_cascade.detectMultiScale(gray,1.1,5)

    for(x,y,w,h) in faces:
        return frame[y:y+h,x:x+w]

    return None


def preprocess_frame(frame):

    resized=cv2.resize(frame,(100,100))

    rgb=cv2.cvtColor(resized,cv2.COLOR_BGR2RGB)

    processed=preprocess_input(np.expand_dims(rgb,axis=0))

    return processed

# -----------------------------
# VIDEO STREAM
# -----------------------------

def generate_frames():

    while True:

        success,frame=camera.read()

        if not success:
            break

        cropped=detect_and_crop_face(frame)

        input_frame=cropped if cropped is not None else frame

        preprocessed=preprocess_frame(input_frame)

        prediction=model.predict(preprocessed,verbose=0)

        emotion_index=np.argmax(prediction)

        emotion=emotion_labels[emotion_index]

        cv2.putText(frame,f'Emotion: {emotion}',(10,40),
        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

        ret,buffer=cv2.imencode('.jpg',frame)

        frame=buffer.tobytes()

        yield(b'--frame\r\n'
              b'Content-Type: image/jpeg\r\n\r\n'+frame+b'\r\n')

# -----------------------------
# ROUTES
# -----------------------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/capture')
def capture():
    return render_template('capture.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/upload')
def upload():
    return render_template('upload.html')


@app.route('/gsr')
def gsr():
    return render_template('gsr.html')


# -----------------------------
# GSR DATA API
# -----------------------------

@app.route('/gsr_data')
def gsr_data():

    if arduino is None:
        return jsonify({"gsr_value":0,"stress_level":"Arduino not connected"})

    try:

        value=arduino.readline().decode().strip()

        if value=="":
            return jsonify({"gsr_value":0,"stress_level":"Waiting..."})

        stress=get_stress_level(value)

        return jsonify({
        "gsr_value":value,
        "stress_level":stress
        })

    except:

        return jsonify({
        "gsr_value":0,
        "stress_level":"Error"
        })


# -----------------------------
# PREDICT FROM CAMERA IMAGE
# -----------------------------

@app.route('/predict_picture',methods=['POST'])
def predict_picture():

    data=request.get_json()

    image_data=data['image'].split(',')[1]

    image_bytes=base64.b64decode(image_data)

    np_img=np.frombuffer(image_bytes,np.uint8)

    img_bgr=cv2.imdecode(np_img,cv2.IMREAD_COLOR)

    img_rgb=cv2.cvtColor(img_bgr,cv2.COLOR_BGR2RGB)

    resized=cv2.resize(img_rgb,(100,100))

    normalized=resized/255.0

    image_np=np.expand_dims(normalized,axis=0)

    prediction=model.predict(image_np)

    emotion_index=np.argmax(prediction)

    emotion=emotion_labels[emotion_index]

    emoji_list=emoji_paths.get(emotion,[])

    emoji_path='/'+random.choice(emoji_list) if emoji_list else ''

    return jsonify({
    "emotion":emotion,
    "emoji_path":emoji_path
    })


# -----------------------------
# UPLOAD IMAGE PREDICTION
# -----------------------------

@app.route('/predict_upload',methods=['POST'])
def predict_upload():

    file=request.files['file']

    data=np.frombuffer(file.read(),np.uint8)

    img_bgr=cv2.imdecode(data,cv2.IMREAD_COLOR)

    img_rgb=cv2.cvtColor(img_bgr,cv2.COLOR_BGR2RGB)

    resized=cv2.resize(img_rgb,(100,100))

    normalized=resized/255.0

    image_np=np.expand_dims(normalized,axis=0)

    prediction=model.predict(image_np)

    emotion_index=np.argmax(prediction)

    emotion=emotion_labels[emotion_index]

    emoji_list=emoji_paths.get(emotion,[])

    emoji_path='/'+random.choice(emoji_list) if emoji_list else ''

    img_pil=Image.fromarray(img_rgb)

    buffer=BytesIO()

    img_pil.save(buffer,format="JPEG")

    img_base64=base64.b64encode(buffer.getvalue()).decode()

    return render_template(
    'upload.html',
    emotion=emotion,
    emoji_path=emoji_path,
    uploaded_image=img_base64
    )

# -----------------------------

if __name__=='__main__':
    app.run(debug=True)