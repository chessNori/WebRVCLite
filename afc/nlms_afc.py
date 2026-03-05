import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from afc.base_afc import BaseAFC
from shared.dsp import RealtimeFrequencyShifter

class AFCNLMS(BaseAFC):
    def __init__(self, filter_length: int = 256, block_size: int = 64, 
                 mu: float = 0.05, delta: float = 1e-6, shift_hz: float = 5.0, fs: int = 8000,
                 bulk_delay: int = 400):  # 하드웨어 지연 샘플 수 (400 samples = 50ms) 추가!
        """
        Block-based Normalized Least Mean Squares (NLMS) Adaptive Filter for AFC.
        
        Args:
            filter_length: 적응형 필터의 탭 수 (룸 임펄스 응답 모델링 길이)
            block_size: 한 프레임의 샘플 수 (기본 64 = 8ms)
            mu: 스텝 사이즈 (학습률)
            delta: Zero-division 방지용 상수
            shift_hz: Decorrelation을 위한 주파수 천이량
            fs: 샘플링 레이트
        """
        super().__init__(filter_length, block_size)
        self.mu = mu
        self.delta = delta
        self.bulk_delay = bulk_delay  # <--- 추가
        
        self.W = np.zeros(self.filter_length)
        
        # X 버퍼 길이 확장: (필터 길이 + 블록 사이즈 - 1) + 물리적 지연 시간
        self.x_buffer_len = self.filter_length + self.block_size - 1 + self.bulk_delay
        self.x_buffer = np.zeros(self.x_buffer_len)
        
        self.shifter = RealtimeFrequencyShifter(fs=fs, shift_hz=shift_hz, block_size=self.block_size)

    def process(self, mic_input: np.ndarray) -> np.ndarray:
        D = mic_input.flatten()
        
        # 1. Delay Alignment 적용
        # 최신 출력 신호 쪽의 bulk_delay 만큼의 샘플은 아직 마이크로 돌아오지 않았으므로 제외하고 윈도우 구성
        if self.bulk_delay > 0:
            valid_x = self.x_buffer[:-self.bulk_delay]
        else:
            valid_x = self.x_buffer
            
        windows = sliding_window_view(valid_x, self.filter_length)
        X_matrix = np.fliplr(windows)
        
        # 2. 에코 추정 및 오차 계산
        Y_hat = X_matrix @ self.W
        E = D - Y_hat
        
        # 3. Decorrelation
        X_out = self.shifter.process(E)
        
        # 4. 필터 가중치 업데이트 (mu 값을 0.05로 하향 조정하여 발산 방지)
        X_power = np.sum(X_matrix**2, axis=1) + self.delta
        step = (self.mu * E) / X_power
        delta_W = X_matrix.T @ step
        
        self.W += delta_W / self.block_size
        
        # 5. 버퍼 업데이트
        self.x_buffer = np.roll(self.x_buffer, -self.block_size)
        self.x_buffer[-self.block_size:] = X_out
        
        return X_out