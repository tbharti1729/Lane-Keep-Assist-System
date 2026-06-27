import cv2 as cv
import numpy as np

img = np.zeros((400, 600, 3), dtype=np.uint8)
cv.putText(img, "OpenCV window test", (50, 200), cv.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
cv.imshow("test", img)
cv.waitKey(0)
cv.destroyAllWindows()