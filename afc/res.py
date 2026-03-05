import numpy as np

class ResidualEchoSuppressor:
    def __init__(self, block_size: int = 64, aggressiveness: float = 3.0, alpha: float = 0.8, floor: float = 0.05):
        """
        주파수 도메인 기반의 비선형 잔여 에코 억제기 (RES)
        
        Args:
            block_size: 프레임 크기 (기본 64)
            aggressiveness (beta): 억제 강도. 값이 클수록 잔향을 더 강하게 잘라냄.
            alpha: 마스크의 시간 스무딩 계수 (0.0 ~ 1.0). 클수록 마스크가 부드럽게 변함 (Artifact 방지).
            floor: 마스킹 최소 게인. 0으로 완전히 깎아버리면 Musical Noise가 발생하므로 하한선 설정.
        """
        self.block_size = block_size
        self.aggressiveness = aggressiveness
        self.alpha = alpha
        self.floor = floor
        
        # rfft의 결과 길이는 (block_size // 2 + 1)
        self.num_bins = block_size // 2 + 1
        self.prev_mask = np.ones(self.num_bins)

    def process(self, E: np.ndarray, Y_hat: np.ndarray) -> np.ndarray:
        """
        E: NLMS를 통과한 잔여 오차 신호
        Y_hat: NLMS가 추정한 에코 신호
        """
        # 1. 주파수 도메인 변환 (Real FFT)
        E_fft = np.fft.rfft(E)
        Y_hat_fft = np.fft.rfft(Y_hat)
        
        # 2. 파워 스펙트럼 계산
        P_E = np.abs(E_fft) ** 2
        P_Y_hat = np.abs(Y_hat_fft) ** 2
        
        # 3. 비선형 마스크 생성 (Wiener Filter 기반의 Spectral Subtraction 변형)
        # 잔여 오차 대비 추정 에코의 파워가 클수록 마스크 값은 0에 가까워짐
        SNR_pseudo = P_E / (P_Y_hat * self.aggressiveness + 1e-10)
        mask = 1.0 - (1.0 / (SNR_pseudo + 1.0))
        
        # 4. 시간 축 스무딩 및 Floor 적용 (Artifact 최소화)
        mask = self.alpha * self.prev_mask + (1.0 - self.alpha) * mask
        self.prev_mask = mask
        mask = np.clip(mask, self.floor, 1.0)
        
        # 5. 마스크 적용 및 시간 도메인 복원
        E_suppressed_fft = E_fft * mask
        E_suppressed = np.fft.irfft(E_suppressed_fft, n=self.block_size)
        
        return E_suppressed