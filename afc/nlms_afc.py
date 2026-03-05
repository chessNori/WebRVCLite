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
        # [NEW] 3. Double-Talk Detection (DTD)
        # ----------------------------------------------------
        # 블록 내 마이크 입력의 파워와 추정 에코의 파워 계산
        power_D = np.sum(D**2)
        power_Y_hat = np.sum(Y_hat**2)
        
        # 에너지 비율 (Threshold: 통상적으로 2.0 ~ 4.0 사이 사용)
        dtd_threshold = 2.0
        
        # DTD 발동 조건: 마이크 에너지가 에코 추정치 에너지의 X배 이상일 때
        # (Y_hat 파워가 너무 작을 때의 Zero-division 방지를 위해 1e-8 추가)
        is_double_talk = power_D > dtd_threshold * (power_Y_hat + 1e-8)
        
        # (디버깅용: 콘솔에 너무 많이 찍히면 주석 처리하세요)
        # if is_double_talk:
        #     print("Double-Talk Detected! Freezing filter.")
        # ----------------------------------------------------
        
        # 4. Residual Echo Suppression
        E_res = self.res.process(E, Y_hat)
        
        # 5. Decorrelation
        X_out = self.shifter.process(E_res)
        
        output_gain = 1.0  # recommended: 0.6
        X_out = X_out * output_gain
        X_out = np.clip(X_out, -0.99, 0.99)
        
        # ----------------------------------------------------
        # [NEW] 6. 필터 가중치 업데이트 (DTD 조건 분기)
        # ----------------------------------------------------
        # Double-Talk 상황이 아닐 때만 필터를 업데이트(학습)합니다.
        if not is_double_talk:
            X_power = np.sum(X_matrix**2, axis=1) + self.delta
            step = (self.mu * E) / X_power
            delta_W = X_matrix.T @ step
            self.W += delta_W / self.block_size
        # Double-Talk 상황이면 self.W는 기존 값 그대로 유지 (Freeze)
        
        # 7. 버퍼 업데이트
        self.x_buffer = np.roll(self.x_buffer, -self.block_size)
        self.x_buffer[-self.block_size:] = X_out
        
        return X_out