from typing import Dict, List
import json
class QuickNeuroAnalyzer:
    """Сверхпростой анализатор для быстрых проверок"""
    
    @staticmethod
    def estimate_performance(network_path: str, num_pe: int = 4) -> Dict:
        """Оценка производительности за 1 вызов"""
        with open(network_path, 'r') as f:
            network = json.load(f)
            
        total_connections = 0
        total_weights = 0
        
        for layer in network['layers']:
            neurons = layer['num_neurons']
            inputs = layer['input_size']
            total_connections += neurons * (inputs + 1)
            total_weights += neurons * inputs
            
        time_cycles = total_connections / num_pe * 1.3
        memory_kb = (total_weights * 4) / 1024
        
        return {
            'network': network_path,
            'estimated_cycles': int(time_cycles),
            'memory_kb': round(memory_kb, 1),
            'connections': total_connections,
            'efficiency_note': 'Быстрая оценка - для точных результатов используйте полный симулятор'
        }
    
    @staticmethod
    def compare_quickly(network_paths: List[str], num_pe:int):
        """Быстрое сравнение сетей"""
        print("=== БЫСТРОЕ СРАВНЕНИЕ СЕТЕЙ ===")
        print("Сеть | Циклы | Память (KB) | Соединения")
        print("-" * 50)
        
        for path in network_paths:
            result = QuickNeuroAnalyzer.estimate_performance(path, num_pe)
            print(f"{result['network']:15} | {result['estimated_cycles']:6} | {result['memory_kb']:11.1f} | {result['connections']:10}")