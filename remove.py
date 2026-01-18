import cv2
import numpy as np

def remove_spiral(image_path, output_path="cleaned_image.png", threshold=180):
    # Load image
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Create a mask for darker pixels (pencil marks)
    mask = gray < threshold  # adjust threshold based on spiral darkness
    
    # Set dark pixels to white
    img[mask] = [255, 255, 255]
    
    # Save and return result
    cv2.imwrite(output_path, img)
    return img


if __name__ ==  "__main__":
    resulted_image = remove_spiral('unknown_images/image.jpg')
    resulted_image.save("unknown_images/resulted_image.jpg")
