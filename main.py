import cv2
import numpy as np
import matplotlib.pyplot as plt


image = cv2.imread('example.jpg')


image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("RGB image")
plt.show()


gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plt.imshow(gray_image, cmap='gray')
plt.title("gray image")
plt.show()


CI = image[100:300, 200:400]
CRGB = cv2.cvtColor(CI, cv2.COLOR_BGR2RGB)
plt.imshow(CRGB)
plt.title("cropped regioin")
plt.show()


(h, w) = image.shape[:2]
center = (w // 2, h // 2)
M = cv2.getRotationMatrix2D(center, 270, 1.0)
rotated = cv2.warpAffine(image, M, (w, h))
RRGB = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
plt.imshow(RRGB)
plt.title("image but rotated")
plt.show()


BM = np.ones(image.shape, dtype="uint8") * 50
brighter = cv2.add(image, BM)
BRGB= cv2.cvtColor(brighter, cv2.COLOR_BGR2RGB)
plt.imshow(BRGB)
plt.title("a brighter image")
plt.show()


cv2.imwrite('gray/grayscale_image.jpg', gray_image)
cv2.imwrite('crop/cropped_image.jpg', CI)
cv2.imwrite('rotated/rotated_image.jpg', rotated)
cv2.imwrite('brighter/brighter_image.jpg', brighter)
