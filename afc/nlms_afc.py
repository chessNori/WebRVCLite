import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from afc.base_afc import BaseAFC
from shared.dsp import RealtimeFrequencyShifter
from afc.res import ResidualEchoSuppressor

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
        self.res = ResidualEchoSuppressor(block_size=self.block_size, aggressiveness=3.0)

    def process(self, mic_input: np.ndarray) -> np.ndarray:
        D = mic_input.flatten()
        
        # 1. Delay Alignment
        safety_margin = 50
        effective_delay = max(0, self.bulk_delay - safety_margin)
        required_len = self.filter_length + self.block_size - 1
        
        if effective_delay > 0:
            valid_x = self.x_buffer[-(required_len + effective_delay) : -effective_delay]
        else:
            valid_x = self.x_buffer[-required_len:]
            
        windows = sliding_window_view(valid_x, self.filter_length)
        X_matrix = np.fliplr(windows)
        
        # 2. 에코 추정 및 오차 계산
        Y_hat = X_matrix @ self.W
        E = D - Y_hat
        
        # ----------------------------------------------------
        # [NEW] 3. Residual Echo Suppression (비선형 잔향 억제)
        E_res = self.res.process(E, Y_hat)
        # ----------------------------------------------------
        
        # 4. Decorrelation (RES를 통과하여 꼬리가 잘린 신호에 주파수 천이 적용)
        X_out = self.shifter.process(E_res)
        
        # 출력 안정화
        output_gain = 1.0  # recommended: 0.6
        X_out = X_out * output_gain
        X_out = np.clip(X_out, -0.99, 0.99)
        
        # 5. 필터 업데이트 (반드시 RES 통과 전의 E 사용!!!)
        X_power = np.sum(X_matrix**2, axis=1) + self.delta
        step = (self.mu * E) / X_power  # <--- E_res가 아닌 E
        delta_W = X_matrix.T @ step
        self.W += delta_W / self.block_size
        
        # 6. 버퍼 업데이트
        self.x_buffer = np.roll(self.x_buffer, -self.block_size)
        self.x_buffer[-self.block_size:] = X_out
        
        return X_out