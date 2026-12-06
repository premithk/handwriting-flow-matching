import cv2
import numpy as np
from pdf2image import convert_from_path
import os

def extract_words_from_pdf(pdf_path, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    pages = convert_from_path(pdf_path, 300)
    word_count = 0

    for page_num, page in enumerate(pages):
        img = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        
        contours, _ = cv2.findContours(dilated.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            if cv2.contourArea(contour) < 100:
                continue
                
            x, y, w, h = cv2.boundingRect(contour)
            roi = img[y:y+h, x:x+w]
            
            output_path = os.path.join(output_folder, f"page_{page_num}_word_{word_count}.png")
            cv2.imwrite(output_path, roi)
            word_count += 1

if __name__ == "__main__":
    extract_words_from_pdf('your_handwriting.pdf', 'output_crops')
