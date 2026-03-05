import numpy as np
import scipy.signal as signal
import sounddevice as sd

class RealtimeFrequencyShifter:
    def __init__(self, fs=8000, shift_hz=5.0, block_size=64, num_taps=31):
        """
        fs: 샘플링 레이트 (8000 Hz)
        shift_hz: 이동시킬 주파수 (3~5 Hz 권장)
        block_size: 프레임 크기 (64 samples = 8ms)
        num_taps: FIR 필터 탭 수 (홀수 권장). 31탭일 경우 Group Delay는 15 samples (약 1.8ms)
        """
        self.fs = fs
        self.shift_hz = shift_hz
        self.block_size = block_size
        self.num_taps = num_taps
        self.delay = num_taps // 2  # Group delay (D)
        
        # 1. FIR Hilbert Transformer 설계 (DC와 Nyquist 주파수 근처 제외)
        bands = [100, fs/2 - 100]
        desired = [1]
        self.h_filter = signal.remez(num_taps, bands, desired, type='hilbert', fs=fs)
        
        # 2. 상태(State) 변수 초기화
        # Overlap-Save를 위한 이전 블록 데이터 저장소
        self.x_history = np.zeros(num_taps - 1)
        # 캐리어 파형의 위상 연속성을 위한 변수
        self.phase = 0.0

    def process(self, x_block):
        """
        x_block: (64,) shape의 1D numpy array
        return: 주파수가 shift된 (64,) shape의 1D numpy array
        """
        # 1. Overlap-Save: 이전 히스토리와 현재 블록 결합
        x_pad = np.concatenate((self.x_history, x_block))
        
        # 다음 블록을 위해 히스토리 업데이트
        self.x_history = x_pad[-(self.num_taps - 1):]
        
        # 2. Hilbert Transform (valid convolution 사용 시 정확히 block_size만큼 출력됨)
        x_hilbert = np.convolve(x_pad, self.h_filter, mode='valid')
        
        # 3. 원본 신호 지연 보상 (Group Delay D 맞추기)
        # x_pad 배열에서 valid convolution 결과의 중앙 탭에 해당하는 원본 신호를 추출
        x_delayed = x_pad[self.delay : self.delay + self.block_size]
        
        # 4. Local Oscillator (캐리어 파형) 생성
        n_idx = np.arange(self.block_size)
        omega = 2.0 * np.pi * self.shift_hz / self.fs
        phases = self.phase + omega * n_idx
        
        cos_carrier = np.cos(phases)
        sin_carrier = np.sin(phases)
        
        # 위상 업데이트 (오버플로우 방지를 위해 2pi로 모듈러 연산)
        self.phase = (self.phase + omega * self.block_size) % (2.0 * np.pi)
        
        # 5. Single Sideband Modulation 적용 (Upper Sideband)
        y_block = x_delayed * cos_carrier - x_hilbert * sin_carrier
        
        return y_block
    


def estimate_bulk_delay(fs: int = 8000, duration: float = 1.0) -> int:
    """
    White Noise를 재생 및 녹음하여 상호상관(Cross-correlation)을 통해
    스피커-마이크 간의 하드웨어 지연(Bulk Delay) 샘플 수를 추정합니다.
    """
    print("\n[*] Starting Delay Calibration... Please stay quiet for 1 second.")
    
    # 1. Probe 신호 생성 (White Noise)
    # 전체 duration 중 0.5초 길이의 노이즈 버스트 생성
    probe_len = int(fs * (duration * 0.5))
    noise = np.random.randn(probe_len)
    
    # 클릭 노이즈 방지를 위한 Fade in/out
    window = np.hanning(100)
    noise[:50] *= window[:50]
    noise[-50:] *= window[-50:]
    
    # 0.1초 대기 후 노이즈 재생 (앞뒤 공백 확보)
    test_signal = np.zeros(int(fs * duration))
    start_idx = int(fs * 0.1)
    test_signal[start_idx : start_idx + probe_len] = noise

    # 2. 재생 및 동시 녹음 (blocking 모드로 1초간 점유)
    # 주의: 채널 수나 기기 인덱스는 본인 환경에 맞게 조정 필요
    recording = sd.playrec(test_signal, samplerate=fs, channels=1, blocking=True)
    recording = recording.flatten()

    # 3. 상호상관(Cross-correlation) 계산
    # test_signal(Reference)과 recording(Mic Input) 비교
    correlation = signal.correlate(recording, test_signal, mode='full')
    lags = signal.correlation_lags(len(recording), len(test_signal), mode='full')
    
    # 4. 최대 상관도를 가지는 Lag(지연 샘플 수) 탐색
    delay_idx = np.argmax(correlation)
    delay_samples = lags[delay_idx]

    if delay_samples < 0:
        print("[!] Warning: Negative delay computed. Setting to 0.")
        delay_samples = 0
        
    print(f"[*] Calibration Complete: Estimated Bulk Delay = {delay_samples} samples ({delay_samples/fs*1000:.1f} ms)\n")
    return int(delay_samples)