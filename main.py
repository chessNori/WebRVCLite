import time
from audio_io.stream import AudioStreamer

def main():
    # 1. 스트리머 객체 생성 (기본 Pass-through 모드)
    # block_size를 64로 하면 약 8ms의 지연(Latency)이 발생합니다.
    streamer = AudioStreamer(sample_rate=8000, block_size=64, channels=1)
    
    try:
        # 2. 스트림 시작
        streamer.start()
        print("이어폰을 통해 자신의 목소리가 들리는지 확인하세요. (종료하려면 Ctrl+C 입력)")
        
        # 메인 스레드가 종료되지 않도록 무한 대기
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n사용자에 의해 종료를 요청받았습니다.")
    finally:
        # 3. 자원 해제
        streamer.stop()

if __name__ == "__main__":
    main()