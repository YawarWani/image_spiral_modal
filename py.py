import cv2
import numpy as np

# Load color image
img = cv2.imread("spiral.jpg")


# Convert to grayscale only for intensity calculation
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# Flatten grayscale for processing
gray_flat = gray.flatten()
print(gray_flat)

# Compute average intensity
avg_intensity = np.mean(gray_flat)



print("Average intensity:", avg_intensity)


# Create a mask for low-intensity pixels
mask = gray < 100


# Copy original image for modification
modified = img.copy()

# Replace low-intensity pixel regions with the average color value
# (applied equally to all channels)
modified[mask] = avg_intensity

print(modified)
exit(0)
# Show results
cv2.imshow("Original", img)
cv2.imshow("Modified (Low Pixels Replaced by Mean)", modified)
cv2.waitKey(0)
cv2.destroyAllWindows()
