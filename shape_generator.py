import numpy as np
import matplotlib.pyplot as plt

class ShapeGenerator:
    @staticmethod
    def create_circle():
        """Создание круга"""
        img = np.zeros((7, 7)) + 1
        center = (3, 3)
        radius = 2.5
        
        for i in range(7):
            for j in range(7):
                distance = np.sqrt((i - center[0])**2 + (j - center[1])**2)
                if distance <= radius:
                    img[i, j] = 0
        for i in range(7):
            for j in range(7):
                distance = np.sqrt((i - center[0])**2 + (j - center[1])**2)
                if distance <= radius - 1:
                    img[i, j] = 1

        return img.flatten()
    
    @staticmethod
    def create_square():
        """Создание квадрата"""
        img = np.zeros((7, 7)) + 1
        img[1:6, 1:6] = 0 
        img[2:5, 2:5] = 1
        return img.flatten()
    
    @staticmethod
    def create_triangle():
        """Создание треугольника"""
        img = np.zeros((7, 7)) + 1
        width = 0
        start_col = 0
        
        for i in range(1, 6):
            width = (i - 1) * 2 + 1
            start_col = 3 - (i - 1)
            for j in range(width):
                col = start_col + j
                if 0 <= col < 7:
                    if j == 0 or j == width - 1 or i == 5:
                        img[i, col] = 0
        
        return img.flatten()
    
    @staticmethod
    def create_broken_triangles(num_triangles=10):
        """Создание треугольников со смещенными пикселями"""
        triangles = []
        
        for _ in range(num_triangles):
            img = np.ones((7, 7))
            img[1, 3] = 0
 
            for i in range(2, 5):
                left_pos = 3 - (i - 1)
                right_pos = 3 + (i - 1)
                img[i, left_pos] = 0   
                img[i, right_pos] = 0 
            
            for j in range(1, 6):
                img[5, j] = 0
            broken_img = img.copy()
            black_pixels = np.argwhere(broken_img == 0)
            
            if len(black_pixels) > 0:
                random_pixel_idx = np.random.randint(0, len(black_pixels))
                row, col = black_pixels[random_pixel_idx]
                directions = [(-1, 0), (1, 0), (0, -1), (0, 1), 
                            (-1, -1), (-1, 1), (1, -1), (1, 1)]
                
                np.random.shuffle(directions)
                moved = False
                
                for dr, dc in directions:
                    new_row, new_col = row + dr, col + dc
                    
                  
                    if (0 <= new_row < 7 and 0 <= new_col < 7 and 
                        broken_img[new_row, new_col] == 1):
                        
                        
                        broken_img[row, col] = 1  
                        broken_img[new_row, new_col] = 0
                        moved = True
                        break
                
                
                if not moved:
                    triangles.append(img.flatten())
                else:
                    triangles.append(broken_img.flatten())
            else:
                triangles.append(img.flatten())
        
        return np.array(triangles)
    @staticmethod
    def create_broken_circles(num_circles=10):
        """Создание кругов со смещенными пикселям"""
        circles = []
        
        for _ in range(num_circles):
            img = np.ones((7, 7))
            center = (3, 3)
            radius = 2.5
            
            for i in range(7):
                for j in range(7):
                    distance = np.sqrt((i - center[0])**2 + (j - center[1])**2)
                    if distance <= radius:
                        img[i, j] = 0
            for i in range(7):
                for j in range(7):
                    distance = np.sqrt((i - center[0])**2 + (j - center[1])**2)
                    if distance <= radius - 1:
                        img[i, j] = 1
            
            
            broken_img = img.copy()
            num_changes = np.random.randint(2, 6)  
            
            for _ in range(num_changes):
                i, j = np.random.randint(0, 7, 2)
                broken_img[i, j] = 1 - broken_img[i, j]
            
            circles.append(broken_img.flatten())
    
        return np.array(circles)

    @staticmethod
    def create_broken_squares(num_squares=10):
        """Создание квадратов со смещенными пикселям"""
        squares = []
        
        for _ in range(num_squares):
            
            img = np.ones((7, 7))
            img[1:6, 1:6] = 0
            img[2:5, 2:5] = 1
            
            
            broken_img = img.copy()
            num_changes = np.random.randint(2, 6)  
            
            for _ in range(num_changes):
                i, j = np.random.randint(0, 7, 2)
                broken_img[i, j] = 1 - broken_img[i, j]  
            
            squares.append(broken_img.flatten())
        
        return np.array(squares)
    
    @staticmethod
    def generate_dataset(num_samples_per_class=50):
        """Генерация набора данных"""
        X = []
        y = []
        
        # Генерация кругов
        for _ in range(num_samples_per_class):
            circle = ShapeGenerator.create_circle()
            X.append(circle)
            y.append([1, 0, 0])  
        
        # Генерация квадратов
        for _ in range(num_samples_per_class):
            square = ShapeGenerator.create_square()
            X.append(square)
            y.append([0, 1, 0]) 
        
        # Генерация треугольников
        for _ in range(num_samples_per_class):
            triangle = ShapeGenerator.create_triangle()
            X.append(triangle)
            y.append([0, 0, 1])  
        
        return np.array(X), np.array(y)
    
    @staticmethod
    def add_noise(images, noise_level=0.1):
        """Добавление шума к изображениям"""
        noisy_images = images.copy()
        for i in range(len(images)):
            noise_mask = np.random.random(49) < noise_level
            noisy_images[i][noise_mask] = 1 - noisy_images[i][noise_mask]
        return noisy_images
    
    @staticmethod
    def visualize_shapes():
        """Визуализация генерируемых фигур"""
        circle = ShapeGenerator.create_circle().reshape(7, 7)
        square = ShapeGenerator.create_square().reshape(7, 7)
        triangle = ShapeGenerator.create_triangle().reshape(7, 7)
        
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        
        axes[0].imshow(circle, cmap='gray')
        axes[0].set_title('Круг')
        axes[0].axis('off')
        
        
        axes[1].imshow(square, cmap='gray')
        axes[1].set_title('Квадрат')
        axes[1].axis('off')
        
        axes[2].imshow(triangle, cmap='gray')
        axes[2].set_title('Треугольник')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.grid(True)
        plt.show()

