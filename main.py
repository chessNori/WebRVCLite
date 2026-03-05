import os
import time
from datetime import datetime
import numpy as np
import sounddevice as sd
from scipy.io import wavfile

from audio_io.stream import AudioStreamer
from afc.nlms_afc import AFCNLMS
from shared.dsp import estimate_bulk_delay

def main():
    fs = 8000
    block_size = 64
    shift_hz = 5.0
    
    auto_calibrate = False
    manual_delay = 640
    test_category = 'delay'
    
    # 1. 저장 디렉토리 생성
    save_dir = "test_rec_data/nlms_afc"
    os.makedirs(save_dir, exist_ok=True)

    if auto_calibrate:
        print("[*] Auto Calibration is ON.")
        bulk_delay = estimate_bulk_delay(fs=fs, duration=1.0)
        if bulk_delay > fs:
            bulk_delay = 630
    else:
        bulk_delay = manual_delay

    print(f"[*] Initializing AFC (Filter Length: 256, Shift: {shift_hz}Hz, Bulk Delay: {bulk_delay})")
    afc_module = AFCNLMS(
        filter_length=512, 
        block_size=block_size, 
        mu=0.05, 
        shift_hz=shift_hz, 
        fs=fs, 
        bulk_delay=bulk_delay
    )

    # 2. 레코딩용 리스트 초기화
    mic_records = []
    out_records = []

    def process_frame(indata: np.ndarray, tc=test_category) -> np.ndarray:
        x = indata.flatten()
        
        # AFC 처리
        if tc == 'bipass':
            y = x
        else:
            y = afc_module.process(x)
        out_shaped = y.reshape(indata.shape)
        
        # 메모리에 복사본 저장 (실시간 디스크 I/O 방지)
        mic_records.append(indata.copy())
        out_records.append(out_shaped.copy())
        
        return out_shaped

    print("[*] Starting AudioStreamer...")
    try:
        streamer = AudioStreamer(sample_rate=fs, block_size=block_size)
        streamer.set_process_func(process_frame)
        
        streamer.start()
        print("[*] Stream is running. Recording in progress...")
        print("[*] Press Ctrl+C to stop and save files.")
        
        while True:
            time.sleep(0.1)
            
    except KeyboardInterrupt:
        print("\n[*] KeyboardInterrupt detected.")
    finally:
        print("[*] Stopping stream...")
        streamer.stop()
        
        # 3. 종료 시 누적된 데이터를 WAV 파일로 저장
        if mic_records and out_records:
            print("[*] Saving recorded audio data...")
            mic_audio = np.concatenate(mic_records, axis=0)
            out_audio = np.concatenate(out_records, axis=0)
            
            # 파일명에 타임스탬프 부여
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            mic_path = os.path.join(save_dir, f"{test_category}_mic_in_{timestamp}.wav")
            out_path = os.path.join(save_dir, f"{test_category}_speaker_out_{timestamp}.wav")
            
            # float32 형식으로 저장 (클리핑 여부 확인 용이)
            wavfile.write(mic_path, fs, mic_audio.astype(np.float32))
            wavfile.write(out_path, fs, out_audio.astype(np.float32))
            
            print(f"[*] Saved: {mic_path}")
            print(f"[*] Saved: {out_path}")

if __name__ == "__main__":
    main()