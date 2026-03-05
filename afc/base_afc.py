import abc
import numpy as np

class BaseAFC(abc.ABC):
    """
    Acoustic Feedback Cancellation (AFC)를 위한 추상 베이스 클래스.
    """
    def __init__(self, filter_length: int, block_size: int):
        self.filter_length = filter_length
        self.block_size = block_size

    @abc.abstractmethod
    def process(self, mic_input: np.ndarray) -> np.ndarray:
        """
        마이크 입력 신호 d(n)을 받아 에코를 제거하고, 
        스피커로 내보낼 출력 신호 x(n)을 반환하는 메인 파이프라인.
        
        파이프라인 내부 논리 흐름:
        1. y_hat(n) 추정: W^T * X
        2. e(n) 계산: d(n) - y_hat(n)
        3. x(n) 생성: FrequencyShift(e(n)) (Decorrelation)
        4. 필터 W 업데이트
        
        Args:
            mic_input (np.ndarray): (block_size,) shape의 마이크 입력 배열
            
        Returns:
            np.ndarray: (block_size,) shape의 스피커 출력 배열
        """
        pass