# 1-IMPORTATION DES PACKAGES
import cv2
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np


capture = cv2.VideoCapture(0)
# 2-INITIALISER MEDIAPIPE
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands = 1, min_detection_confidence = 0.7)
mpDraws = mp.solutions.drawing_utils
# 3-INITIALISER LE MODELE DE RECONNAISSANCE DES GESTES DE LA MAIN
model = load_model('mp_hand_gesture')
# 4-CHARGER LES NOMS DES CLASSES
file = open('gesture.names', 'r')
classnames = file.read().split('\n')
file.close()
print(classnames)
# 5-INITIALISER LECTURE IMAGE PAR WEBCAM
while True:
    success, img = capture.read()
    x, y, z = img.shape
    img = cv2.flip(img, 1)
    imgcolor = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

    #get hand landmark prediction
    result = hands.process(imgcolor)
    #print(result.multi_hand_landmarks)
# 6-DETECTEZ LES LIGNES DE LA MAIN
    if result.multi_hand_landmarks:
        landmarks = []
        for handslms in result.multi_hand_landmarks:
            for lm in handslms.landmark:
                lmx = int (lm.x*x)
                lmy = int (lm.y*y)

                landmarks.append([lmx, lmy])
            mpDraws.draw_landmarks(img, handslms, mpHands.HAND_CONNECTIONS)
            #print(id, lm)
# 7-RECONNAITRE LES SIGNES DE LA MAIN
            prediction = model.predict([landmarks])
            #print(prediction)
            classId = np.argmax(prediction)
            className = classnames[classId]
            #print(className)
            cv2.putText(img, className, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)






#AFFICHER LA SORTIE FINALE
    cv2.imshow("Sortie", img)
    if cv2.waitKey(1) == ord(" "):
        break


#ACTIVER LA WEBCAM ET ARRETER LES AUTRES ACTIVITES
capture.release()
cv2.destroyAllWindows()