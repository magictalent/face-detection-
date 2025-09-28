import cv2

# Load the pre-trained deep learning model
modelFile = "../models/res10_300x300_ssd_iter_140000.caffemodel"
configFile = "../models/deploy.prototxt"
net = cv2.dnn.readNetFromCaffe(configFile, modelFile)

# Load image
image = cv2.imread("../data/test.jpg")
(h, w) = image.shape[:2]

# Prepare input blob for CNN
blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 
                             1.0, (300, 300), (104.0, 177.0, 123.0))

# Forward pass
net.setInput(blob)
detections = net.forward()

# Loop through detections
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:  # threshold
        box = detections[0, 0, i, 3:7] * [w, h, w, h]
        (startX, startY, endX, endY) = box.astype("int")

        cv2.rectangle(image, (startX, startY), (endX, endY), (0, 255, 0), 2)
        text = f"{confidence*100:.2f}%"
        cv2.putText(image, text, (startX, startY-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# Show result
cv2.imshow("Deep Learning Face Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
