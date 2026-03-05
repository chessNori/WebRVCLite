import time
import numpy as np
import sounddevice as sd

# 구현하신 디렉토리 구조에 맞게 임포트 경로 확인
from audio_io.stream import AudioStreamer
from shared.dsp import RealtimeFrequencyShifter

def main():
    # 1. 시스템 파라미터 설정 (8kHz, 64 samples = 8ms)
    fs = 8000
    block_size = 64
    shift_hz = 100.0  # 5Hz 상향 천이

    print(f"[*] Initializing Frequency Shifter (Shift: {shift_hz}Hz, Block Size: {block_size})")
    shifter = RealtimeFrequencyShifter(fs=fs, shift_hz=shift_hz, block_size=block_size)

    # 2. 오디오 처리 콜백 함수 정의
    def process_frame(indata: np.ndarray) -> np.ndarray:
        """
        indata: (block_size, channels) 형태의 numpy 배열 (예: 64, 1)
        """
        # DSP 처리를 위해 1D 배열로 변환
        x = indata.flatten()
        
        # 주파수 천이 적용 (Decorrelation)
        y = shifter.process(x)
        
        # AudioStreamer가 요구하는 원래 shape으로 복원하여 반환
        return y.reshape(indata.shape)

    # 3. AudioStreamer 초기화 및 파이프라인 연결
    print("[*] Starting AudioStreamer...")
    try:
        # AudioStreamer의 인스턴스화 파라미터는 실제 구현에 맞게 조정하세요.
        streamer = AudioStreamer(sample_rate=fs, block_size=block_size)
        streamer.set_process_func(process_frame)
        
        streamer.start()
        print("[*] Stream is running. Speak into the microphone.")
        print("[*] Press Ctrl+C to stop.")
        
        # 메인 스레드 대기
        while True:
            time.sleep(0.1)
            
    except KeyboardInterrupt:
        print("\n[*] KeyboardInterrupt detected.")
    except Exception as e:
        print(f"\n[!] Exception occurred: {e}")
    finally:
        print("[*] Stopping stream and releasing resources...")
        streamer.stop()

if __name__ == "__main__":
    main()