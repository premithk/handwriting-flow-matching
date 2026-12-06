import os
import tkinter as tk
from PIL import Image, ImageTk

class LabelerApp:
    def __init__(self, root, folder_path):
        self.root = root
        self.folder_path = folder_path
        self.images = [f for f in os.listdir(folder_path) if f.endswith('.png') and f.startswith('page_')]
        self.current_idx = 0

        self.img_label = tk.Label(root)
        self.img_label.pack(pady=20)

        self.entry = tk.Entry(root, font=('Arial', 24))
        self.entry.pack(pady=10)
        self.entry.bind('<Return>', self.save_and_next)
        
        self.entry.focus()
        self.load_image()

    def load_image(self):
        if self.current_idx < len(self.images):
            img_name = self.images[self.current_idx]
            img_path = os.path.join(self.folder_path, img_name)
            
            img = Image.open(img_path)
            img = img.resize((img.width * 2, img.height * 2), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            
            self.img_label.config(image=photo)
            self.img_label.image = photo
            self.root.title(f"Labeling: {self.current_idx + 1} / {len(self.images)}")
        else:
            self.root.quit()

    def save_and_next(self, event):
        typed_text = self.entry.get().strip()
        if typed_text:
            old_name = self.images[self.current_idx]
            old_path = os.path.join(self.folder_path, old_name)
            
            safe_text = "".join(c for c in typed_text if c.isalnum() or c in (' ', '-', '_'))
            new_name = f"{safe_text}_{self.current_idx}.png"
            new_path = os.path.join(self.folder_path, new_name)
            
            os.rename(old_path, new_path)
            
        self.entry.delete(0, tk.END)
        self.current_idx += 1
        self.load_image()

if __name__ == "__main__":
    root = tk.Tk()
    app = LabelerApp(root, 'output_crops')
    root.mainloop()
