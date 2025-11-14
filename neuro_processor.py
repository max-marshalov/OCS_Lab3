import simpy
import math
import numpy as np
from typing import List, Dict

from bus_matrix import BusMatrix
from io_controller import IOController
from processing_element import ProcessingElement

class Neuroprocessor:
    def __init__(self, num_pe: int = 4, shared_memory_size: int = 4096):
        self.env = simpy.Environment()
        self.num_pe = min(max(3, num_pe), 7)  # От 3 до 7 ядер
        self.shared_memory_size = shared_memory_size
        self.network_ready = False
        self.network_architecture = None
        
        # Инициализация компонентов
        self.bus_matrix = BusMatrix(self.env, self.num_pe, shared_memory_size)
        self.io_controller = IOController(self.env, self.bus_matrix)
        
        # Создание вычислительных ядер
        self.processing_elements = []
        for i in range(self.num_pe):
            pe = ProcessingElement(i, local_memory_size=1024, env=self.env)
            pe.set_bus_interface(self.bus_matrix)
            self.processing_elements.append(pe)
            
        # Настройка прямых каналов
        self.setup_direct_channels()
        
        # Запуск тактового генератора
        self.env.process(self.bus_matrix.clock_tick())
        
    def setup_direct_channels(self):
        """Настройка прямых каналов между PE"""
        for i, pe_i in enumerate(self.processing_elements):
            for j, pe_j in enumerate(self.processing_elements):
                if i != j:
                    channel = simpy.Store(self.env)
                    pe_i.add_direct_channel(j, channel)
                    
    def send_data_direct(self, source_pe: int, target_pe: int, data: List[float]):
        """Прямая передача данных между PE"""
        if source_pe == target_pe:
            return None
            
        source = self.processing_elements[source_pe]
        if target_pe in source.direct_channels:
            channel = source.direct_channels[target_pe]
            def transfer():
                yield self.env.timeout(1)  # Задержка передачи
                channel.put(data.copy())
                print(f"Direct: PE{source_pe} -> PE{target_pe}: Переданы данные размером {len(data)}")
            return self.env.process(transfer())
        return None
            
    def receive_data_direct(self, target_pe: int, source_pe: int):
        """Получение данных через прямой канал"""
        target = self.processing_elements[target_pe]
        if source_pe in target.direct_channels:
            channel = target.direct_channels[source_pe]
            return channel.get()
        return None
        
    def load_network(self, filename: str) -> bool:
        """Загрузка нейронной сети"""
        success = self.io_controller.load_network_from_file(filename)
        if success:
            self.network_ready = True
            self.network_architecture = self.io_controller.network_architecture
        return success
        
    def distribute_network(self):
        """Распределение сети по PE"""
        if not self.network_ready:
            raise ValueError("Сеть не загружена. Сначала вызовите load_network()")
        self.io_controller.distribute_weights_to_pes(self.processing_elements)
        
    def reset_environment(self):
        """Сброс среды для нового теста без потери загруженной сети"""
        # Сохраняем архитектуру сети
        saved_architecture = self.network_architecture
        saved_network_ready = self.network_ready
        
        # Сохраняем веса в PE
        saved_pe_memories = []
        for pe in self.processing_elements:
            saved_pe_memories.append(pe.local_memory.copy())
        
        # Создаем новую среду
        self.env = simpy.Environment()
        self.bus_matrix = BusMatrix(self.env, self.num_pe, self.shared_memory_size)
        self.io_controller = IOController(self.env, self.bus_matrix)
        
        # Восстанавливаем архитектуру сети
        self.network_architecture = saved_architecture
        self.network_ready = saved_network_ready
        self.io_controller.network_architecture = saved_architecture
        self.io_controller.network_loaded = saved_network_ready
        
        # Восстанавливаем веса в PE
        for i, pe in enumerate(self.processing_elements):
            pe.local_memory = saved_pe_memories[i].copy()
            pe.set_bus_interface(self.bus_matrix)
        
        # Настройка прямых каналов
        self.setup_direct_channels()
        
        # Запуск тактового генератора
        self.env.process(self.bus_matrix.clock_tick())
        
        print("✓ Среда сброшена для нового теста")
        
    def write_input_to_shared_memory(self, input_data: List[float], input_address: int = 0):
        """Запись входных данных в shared memory"""
        def write_process():
            print(f"Запись {len(input_data)} входных данных в shared memory...")
            for i, value in enumerate(input_data):
                write_op = self.bus_matrix.bus_write_operation(-1, input_address + i, value)
                yield write_op
            print("✓ Все входные данные записаны в shared memory")
            
        return self.env.process(write_process())
        
    def run_inference(self, input_data: np.ndarray, input_address: int = 0, output_address: int = 500):
        """Запуск распознавания для плоского массива 49 элементов"""
        def inference_process():
            # Проверка что сеть загружена
            if not self.network_ready or self.network_architecture is None:
                raise ValueError("Сеть не загружена. Сначала вызовите load_network() и distribute_network()")
            
            # Проверка размера входных данных
            if input_data.shape != (49,):
                raise ValueError(f"Ожидается массив формы (49,), получено {input_data.shape}")
            
            # Преобразование numpy array в list
            input_list = input_data.tolist()
            print(f"✓ Получен входной вектор из {len(input_list)} элементов")
            
            # Запись входных данных в shared memory
            yield self.write_input_to_shared_memory(input_list, input_address)
                
            # Послойное выполнение сети
            current_input = input_list
            layers = self.network_architecture['layers']  # Используем сохраненную архитектуру
            
            for layer_id, layer in enumerate(layers):
                print(f"\n--- Обработка слоя {layer_id} ---")
                print(f"Тип: {layer['layer_type']}, входы: {len(current_input)}, нейроны: {layer['num_neurons']}")
                
                # Определение PE, ответственного за этот слой
                pe_id = layer_id % self.num_pe
                pe = self.processing_elements[pe_id]
                
                # Передача данных между PE если нужно
                if layer_id > 0:
                    source_pe = (layer_id - 1) % self.num_pe
                    if source_pe != pe_id:
                        print(f"Передача данных от PE{source_pe} к PE{pe_id}")
                        transfer_process = self.send_data_direct(source_pe, pe_id, current_input)
                        if transfer_process:
                            yield transfer_process
                
                # Обработка слоя
                outputs = pe.process_layer(current_input, layer_id)
                current_input = outputs
                
            # Сохранение результатов
            print(f"\nСохранение результатов в shared memory...")
            yield self.io_controller.store_results_in_shared_memory(current_input, output_address)
            
            print(f"✓ Распознавание завершено. Результаты сохранены по адресу {output_address}")
            return current_input
            
        return self.env.process(inference_process())
    
    def get_results(self, output_address: int, num_results: int) -> List[float]:
        """Получение результатов из shared memory"""
        results = []
        for i in range(num_results):
            result = self.bus_matrix.read_shared_memory(output_address + i)
            results.append(result)
        return results
    
    def interpret_results(self, results: List[float]) -> Dict[str, float]:
        """Интерпретация результатов распознавания"""
        shapes = ["круг", "квадрат", "треугольник"]
        probabilities = {}
        
        # Преобразование выходов в вероятности с помощью softmax
        exp_results = [math.exp(x) for x in results]
        sum_exp = sum(exp_results)
        
        for i, shape in enumerate(shapes):
            probability = exp_results[i] / sum_exp
            probabilities[shape] = probability
            
        return probabilities
