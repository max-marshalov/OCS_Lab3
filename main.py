from neuro_processor import Neuroprocessor
from io_controller import IOController
from bus_matrix  import BusMatrix
from shape_generator import ShapeGenerator
from analyzer import QuickNeuroAnalyzer
import numpy as np

def create_test_vectors():
    """Создание тестовых векторов 49 элементов"""
    vectors = {}
    vectors['circle'] = ShapeGenerator().create_circle()
    vectors['squre'] = ShapeGenerator().create_square()
    vectors['triangle'] = ShapeGenerator().create_triangle()
    
    return vectors

def visualize_vector(vector: np.ndarray, shape_name: str):
    """Визуализация вектора 49 как изображения 7x7"""
    print(f"\n{shape_name}:")
    image = vector.reshape(7, 7)
    for row in image:
        print(' '.join(['█' if pixel > 0.5 else ' ' for pixel in row]))

def main():
    try:
        neuroprocessor = Neuroprocessor(num_pe=3)
        
        if not neuroprocessor.load_network('many_w.json'):
            print("Не удалось загрузить сеть. Проверьте путь к файлу.")
            return
        neuroprocessor.distribute_network()
        test_vectors = create_test_vectors()
        
        # Тестирование на каждом векторе
        for shape_name, vector in test_vectors.items():
            visualize_vector(vector, shape_name)
            process = neuroprocessor.run_inference(vector)
            
            # Запуск симуляции
            neuroprocessor.env.run(until=200)
            
            # Чтение результатов
            results = neuroprocessor.get_results(500, 3)
            probabilities = neuroprocessor.interpret_results(results)
            
            print(f"\nРЕЗУЛЬТАТЫ РАСПОЗНАВАНИЯ:")
            for shape, prob in probabilities.items():
                print(f"  {shape}: {prob:.4f} ({prob*100:.2f}%)")
            
            predicted_shape = max(probabilities.items(), key=lambda x: x[1])
            print(f"\nПРЕДСКАЗАНИЕ: {predicted_shape[0]} (уверенность: {predicted_shape[1]*100:.2f}%)")
            
            if shape_name != list(test_vectors.keys())[-1]:
                neuroprocessor.reset_environment()
        QuickNeuroAnalyzer.compare_quickly(['simple_w.json', 'many_w.json', "deep_w.json"], num_pe=4)
    except Exception as e:
        print(f"Произошла ошибка: {e}")
       

if __name__ == "__main__":
    main()
