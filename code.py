import cv2
import mediapipe as mp
from cvzone.HandTrackingModule import HandDetector
import numpy as np 
import os 
import time


#########################
detector=HandDetector(maxHands=1)

########################
folderpath = "C:\\Users\\sandi\\OneDrive\\Desktop\\hand_painter\\photo"
mylist = os.listdir(folderpath)
#print(mylist)




#only for good pratice for mutliple images 
#but there exists only one image 
overlayList = []
for imPath in mylist:
    fullPath = os.path.join(folderpath, imPath)
    image = cv2.imread(fullPath)
    overlayList.append(image)   
    print(len(overlayList))
    





url ="http://10.227.237.83:8080/video"
cap = cv2.VideoCapture(url)

# Request resolution (may be ignored by phone camera)
cap.set(3, 1280)   # Property 3 → Frame WIDTH
cap.set(4, 720)    # Property 4 → Frame HEIGHT

#intiaization 
drawcolor = (255, 0, 255)#intial draw color pink 
modeText = "IDLE"
eraserText = "ERASER OFF"

xp, yp = 0, 0
brushThickness = 10
eraserThickness = 50
ctime=ptime=0




#just or phone camera not reset every frame 
success, frame = cap.read()
imgCanvas = np.zeros_like(frame)

while True:
    # Read frame from phone camera
    success, frame = cap.read()



    # Check if frame is received
    if not success:
        print("Frame not received")
        break

    # Detect hands and get annotated image
    frame = cv2.flip(frame, 1)
    hands, img = detector.findHands(frame)



    lmList = []  # Landmark list (21 points)
    

    # If hand is detected
    if hands:
        hand = hands[0]                 # First detected hand
        lmList = hand['lmList']          # List of (x, y, z) landmarks
        #print(lmList)                

    # Add top overlay (toolbar)
    # Resize overlay to match current frame width
    h, w, _ = img.shape
    overlay = cv2.resize(overlayList[0], (w, 125))
    img[0:125, 0:w] = overlay
    toolbarHeight = 150


   #FPS
    ctime=time.time()
    fps = int(1/(ctime-ptime)) if (ctime-ptime) > 0 else 0

    ptime=ctime
    cv2.putText(img, f"FPS: {fps}", (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    

    


    # --- SAFETY CHECK ---
    if len(lmList) != 0:

        x1, y1, _ = lmList[8]       # Index fingertip
        x2, y2, _ = lmList[12]     # Middle fingertip

        index_up  = lmList[8][1] < lmList[6][1]
        middle_up = lmList[12][1] < lmList[10][1]

        h, w, _ = img.shape

        # -------- SELECTION MODE (2 fingers up) --------
       

        if index_up and middle_up:
            modeText = "SELECTION MODE"

            xp, yp = 0, 0#forchanging coordinates in selction mode 
            if y1 < toolbarHeight:

            
                if 150 < x1 < 240:
                    print("blue")
                    drawcolor=(255, 0, 0)
                    

              
                elif  260<x1 < 370:
                    print("red")
                    drawcolor=(0, 0, 255)
                    

                elif 370< x1 < 470:
                    
                    print("green")
                    drawcolor=(0, 255, 0)

              
                elif 470<x1 <720:
                    print("eraser")
                    drawcolor=(0, 0,0)
                    
        


        # -------- DRAWING MODE (only index up) --------
        elif index_up and not middle_up:
            modeText = "DRAWING MODE"
            if xp == 0 and yp == 0:# changing the position after drawing 
                xp, yp = x1, y1
            if drawcolor == (0,0,0):
                thickness = eraserThickness
                eraserText = "ERASER ON"

                # 
                #      (x1-half, y1-half)┌──────────┐
                #                        │    ✋    │  ← finger at (x1, y1)
                #    (x1+half, y1+half)  └──────────┘

                # 🔲 ERASER RECTANGLE (visual indicator)
                half = eraserThickness // 2
                cv2.rectangle(
                    img,
                    (x1 - half, y1 - half),
                    (x1 + half, y1 + half),
                    (0, 0, 0), 
                    2
                )
            else:
                thickness = brushThickness



            #cv2.line(image, start_point, end_point, color, thickness)

            cv2.line(imgCanvas, (xp, yp), (x1, y1), drawcolor, thickness)
            xp, yp = x1, y1

            
            print("Drawing mode")


        #putting some text 
        h, w, _ = img.shape

        cv2.putText(img, "MODE: "+modeText,
                    (w - 300, 450),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2)

        cv2.putText(img, eraserText,
                    (w - 300, 425),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255) if drawcolor == (0,0,0) else (255, 255, 255),
                    2)

    





       





    #first creating a gray image 
    imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
    #convering to black and white ---->>> drawing black rest white 
    _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
    #convering back to color for proper display 
    imgInv = cv2.cvtColor(imgInv,cv2.COLOR_GRAY2BGR)

    #only add black image to original image 
    img = cv2.bitwise_and(img,imgInv)
    #add color to image +black lines 
    img = cv2.bitwise_or(img,imgCanvas)



    # Show output window
    cv2.imshow("Phone Camera", img)





    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()



























