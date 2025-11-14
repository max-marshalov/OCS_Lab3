import math

from typing import List
import simpy
class ProcessingElement:
    def __init__(self, pe_id: int, local_memory_size: int, env: simpy.Environment):
        self.pe_id = pe_id
        self.env = env
        self.local_memory = {}  # Хранение весов по слоям
        self.current_layer_data = None
        self.bus_interface = None
        self.direct_channels = {}  # Прямые каналы к другим PE
        
    def set_bus_interface(self, bus_interface):
        self.bus_interface = bus_interface
        
    def add_direct_channel(self, target_pe_id, channel):
        self.direct_channels[target_pe_id] = channel
        
    def load_weights_to_local_memory(self, layer_id: int, weights: List[float], biases: List[float]):
        """Загрузка весов в локальную память"""
        self.local_memory[layer_id] = {
            'weights': weights.copy(),
            'biases': biases.copy()
        }
        print(f"PE{self.pe_id}: Загружены веса для слоя {layer_id} ({len(weights)} нейронов)")
        
    def compute_neuron(self, inputs: List[float], weights: List[float], bias: float) -> float:
        """Вычисление одного нейрона"""
        if len(inputs) != len(weights):
            raise ValueError(f"Размер входов ({len(inputs)}) и весов ({len(weights)}) не совпадает")
            
        # Скалярное произведение
        weighted_sum = sum(input_val * weight for input_val, weight in zip(inputs, weights))
        weighted_sum += bias
        
        # Применение сигмоиды
        return SigmoidActivation.function(weighted_sum)
        
    def process_layer(self, inputs: List[float], layer_id: int) -> List[float]:
        """Обработка одной кучи нейронов"""
        if layer_id not in self.local_memory:
            raise ValueError(f"Веса не загружены в PE{self.pe_id}")
            
        layer_data = self.local_memory[layer_id]
        outputs = []
        
        for i, (weights, bias) in enumerate(zip(layer_data['weights'], layer_data['biases'])):
            output = self.compute_neuron(inputs, weights, bias)
            outputs.append(output)
            
     
        return outputs
    

class SigmoidActivation:
    @staticmethod
    def function(x):
        return 1 / (1 + math.exp(-x))
    
    @staticmethod
    def derivative(x):
        sig = SigmoidActivation.function(x)
        return sig * (1 - sig)

