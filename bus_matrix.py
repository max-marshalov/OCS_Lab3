import simpy
from enum import Enum
class BusState(Enum):
    IDLE = 0
    READING = 1
    WRITING = 2



class BusMatrix:
    def __init__(self, env: simpy.Environment, num_pe: int, shared_memory_size: int = 4096):
        self.env = env
        self.num_pe = num_pe
        self.shared_memory = [0.0] * shared_memory_size
        self.bus_state = BusState.IDLE
        self.current_operation = None
        self.clock_cycle = 0
        
        # Сигналы шины
        self.clk_i = 0
        self.addr_bo = 0
        self.data_bo = 0.0
        self.data_bi = 0.0
        self.wr_o = 0
        self.rd_o = 0
        
    def clock_tick(self):
        """Тактовый генератор"""
        while True:
            yield self.env.timeout(1)
            self.clk_i = (self.clk_i + 1) % 2
            self.clock_cycle += 1
            
    def read_shared_memory(self, address: int) -> float:
        """Чтение из общей памяти (прямой доступ)"""
        if 0 <= address < len(self.shared_memory):
            return self.shared_memory[address]
        else:
            raise ValueError(f"Недопустимый адрес памяти: {address}")
            
    def write_shared_memory(self, address: int, data: float):
        """Запись в общую память (прямой доступ)"""
        if 0 <= address < len(self.shared_memory):
            self.shared_memory[address] = data
        else:
            raise ValueError(f"Недопустимый адрес памяти: {address}")
            
    def bus_read_operation(self, pe_id: int, address: int):
        """Операция чтения через шину"""
        def process_read():
            # Установка сигналов шины
            self.addr_bo = address
            self.bus_state = BusState.READING
            self.rd_o = 1
            
            yield self.env.timeout(2)  
            result = self.read_shared_memory(address)
            self.data_bi = result
            self.rd_o = 0
            self.bus_state = BusState.IDLE
            
            return result
            
        return self.env.process(process_read())
    
    def bus_write_operation(self, pe_id: int, address: int, data: float):
        """Операция записи через шину"""
        def process_write():
            # Установка сигналов шины
            self.addr_bo = address
            self.data_bo = data
            self.bus_state = BusState.WRITING
            self.wr_o = 1
            
            yield self.env.timeout(2)  
            self.write_shared_memory(address, data)
            self.wr_o = 0
            self.bus_state = BusState.IDLE
            
        return self.env.process(process_write())