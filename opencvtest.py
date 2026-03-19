import cv2 as cv
import numpy as np

#opencv is BGR for some reason idk but remember
 
print("OpenCV:", cv.__version__)
img = np.zeros((120, 800, 3), dtype=np.uint8)
cv.putText(img, "JAYDEN IS AWESOME", (10, 80), cv.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 3)
cv.imwrite("hello.png", img)

img=cv.imread('messi5.jpg')
assert img is not None, "file could not be read, check with os.path.exists()"

px = img[100,100]
print(px)
blue = img[100,100,]

# for an  indexing an image [first two are the co-ords of the pixel x,y nest is the colour ,0 is B 2 is R]

print(blue)

img[100,100] = [255,255,255]
print( img[100,100] )

ball = img[280:340, 330:390]

img[273:333, 100:160] = ball