import sounddevice as sd
import numpy as np
import sys

class AudioStreamer:
    def __init__(self, sample_rate=8000, block_size=64, channels=1):
        """
        실시간 오디오 입출력을 담당하는 클래스입니다.
        
        Args:
            sample_rate: 샘플링 주파수 (Hz)
            block_size: 한 번의 콜백(Chunk)에서 처리할 샘플의 수 (지연 시간 결정)
            channels: 오디오 채널 수 (보통 마이크 입력은 1 모노)
        """
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.channels = channels
        self.stream = None
        
        # 외부에서 주입받을 신호 처리 함수 (AEC, Voice Conversion 등)
        # 기본값은 들어온 신호를 그대로 내보내는 'Pass-through' 함수입니다.
        self.process_func = self._pass_through

    def _pass_through(self, indata: np.ndarray) -> np.ndarray:
        """기본 콜백: 아무 처리 없이 입력 신호를 그대로 반환합니다."""
        return indata.copy()

    def set_process_func(self, func):
        """
        나중에 NLMS AEC나 변조 모델이 완성되면 이 메서드를 통해 
        파이프라인 중간에 해당 모듈의 process 함수를 끼워 넣습니다.
        """
        self.process_func = func

    def _audio_callback(self, indata, outdata, frames, time, status):
        """
        사운드 카드의 버퍼가 찰 때마다(block_size 만큼) OS에 의해 자동으로 호출되는 실시간 콜백 함수입니다.
        """
        if status:
            print(f"오디오 스트림 상태 경고: {status}", file=sys.stderr)
            
        try:
            # 1. 마이크 입력 데이터(indata)를 처리 함수로 넘김
            processed_data = self.process_func(indata)
            
            # 2. 처리된 결과를 스피커 출력 버퍼(outdata)에 복사
            outdata[:] = processed_data
            
        except Exception as e:
            print(f"콜백 처리 중 에러 발생: {e}", file=sys.stderr)
            # 에러가 나면 굉음이 나지 않도록 출력을 0(무음)으로 채웁니다.
            outdata.fill(0)

    def start(self):
        """오디오 스트림을 열고 입출력을 시작합니다."""
        print(f"🎤 실시간 오디오 스트림 시작 (Sample Rate: {self.sample_rate}Hz, Block Size: {self.block_size})")
        
        self.stream = sd.Stream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=self.channels,
            callback=self._audio_callback
        )
        self.stream.start()

    def stop(self):
        """오디오 스트림을 안전하게 종료합니다."""
        if self.stream:
            self.stream.stop()
            self.stream.close()
            print("🛑 오디오 스트림 종료 완료.")