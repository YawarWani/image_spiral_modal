import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load image in grayscale
img = cv2.imread('spiral.jpg', 0)

# Step 2: Apply 2D FFT
f = np.fft.fft2(img)

# Step 3: Shift the zero-frequency component to the center
fshift = np.fft.fftshift(f)

# Step 4: Compute magnitude spectrum
magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)  # +1 avoids log(0)

# Step 5: Display original and spectrum
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title('Original Image')
plt.imshow(img, cmap='gray')

plt.subplot(1, 2, 2)
plt.title('Frequency Spectrum (Spectrogram)')
plt.imshow(magnitude_spectrum, cmap='gray')

plt.show()
