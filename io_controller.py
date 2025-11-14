import simpy
import json
from typing import List

from bus_matrix import BusMatrix
from processing_element import ProcessingElement

class IOController:
    def __init__(self, env: simpy.Environment, bus_matrix: BusMatrix):
        self.env = env
        self.bus_matrix = bus_matrix
        self.network_architecture = None
        self.network_loaded = False
        
    def load_network_from_file(self, filename: str) -> bool:
        """Загрузка архитектуры сети из JSON файла"""
        try:
            with open(filename, 'r') as f:
                self.network_architecture = json.load(f)
            
            # Проверка структуры сети
            if 'layers' not in self.network_architecture:
                print("Ошибка: в файле сети отсутствует ключ 'layers'")
                return False
                
            self.network_loaded = True
            print("✓ Сеть успешно загружена из файла")
            print(f"✓ Архитектура: {len(self.network_architecture['layers'])} слоев")
            for i, layer in enumerate(self.network_architecture['layers']):
                print(f"  Слой {i}: {layer['num_neurons']} нейронов, входов: {layer['input_size']}, тип: {layer['layer_type']}")
            return True
            
        except FileNotFoundError:
            print(f"✗ Ошибка: файл '{filename}' не найден")
            return False
        except json.JSONDecodeError as e:
            print(f"✗ Ошибка: неверный формат JSON файла: {e}")
            return False
        except Exception as e:
            print(f"✗ Ошибка загрузки сети: {e}")
            return False
            
    def distribute_weights_to_pes(self, pes: List[ProcessingElement]):
        """Распределение весов по вычислительным ядрам"""
        if not self.network_loaded:
            raise ValueError("Сеть не загружена. Сначала вызовите load_network_from_file()")
            
        layers = self.network_architecture['layers']
        
        # Распределение слоев по PE
        for layer_id, layer in enumerate(layers):
            pe_id = layer_id % len(pes)
            weights = []
            biases = []
            
            for neuron in layer['neurons']:
                weights.append(neuron['weights'])
                biases.append(neuron['bias'])
                
            pes[pe_id].load_weights_to_local_memory(layer_id, weights, biases)
            print(f"✓ Слой {layer_id} распределен на PE{pe_id}")
    
    
    
    def store_results_in_shared_memory(self, results: List[float], start_address: int = 0):
        """Сохранение результатов в общей памяти"""
        def store_process():
            for i, result in enumerate(results):
                write_op = self.bus_matrix.bus_write_operation(-1, start_address + i, result)
                yield write_op
            print(f"✓ Результаты сохранены в shared memory по адресам {start_address}-{start_address + len(results) - 1}")
            
        return self.env.process(store_process())
            
    def load_input_from_shared_memory(self, input_size: int, start_address: int = 0):
        """Загрузка входных данных из общей памяти"""
        def load_process():
            inputs = []
            for i in range(input_size):
                read_op = self.bus_matrix.bus_read_operation(-1, start_address + i)
                result = yield read_op
                inputs.append(result)
            print(f"✓ Загружено {input_size} входных данных из shared memory")
            return inputs
            
        return self.env.process(load_process())