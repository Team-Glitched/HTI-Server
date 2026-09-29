# 자체 신경망 모델 연결 지점

현재 서버는 `artifacts/checkpoints/humtrans-max-v3/vocal-v3-utility-refiner.pt`가 있고
PyTorch를 사용할 수 있으면 `NeuralPitchExtractor`를 기본 사용한다. 체크포인트에는
전체 정확도 목적의 acoustic voicing refiner와 검증셋에서 고른 임계값도 들어 있다.
모델을 불러올 수 없거나
`HTI_PITCH_ENGINE=yin`을 지정하면 `YinPitchExtractor`로 되돌아간다. API와 JSON 계약은
두 엔진에서 동일하다.

## 구현해야 하는 인터페이스

`app/application/ports.py`의 `PitchExtractor`를 구현한다.

```python
class CustomPitchExtractor:
    name = "hti-neural-v1"

    def extract(self, audio: AudioBuffer) -> PitchTrack:
        ...
```

각 `PitchFrame`에는 다음 정보가 필요하다.

- `time_seconds`: 프레임 시작 시간
- `midi_pitch`: 연속 MIDI pitch 또는 무성 구간의 `None`
- `confidence`: 0~1
- `rms`: 해당 프레임의 음량
- `onset`: 같은 음 재발음을 포함한 note onset 여부

구현은 `app/infrastructure/neural_pitch_extractor.py`에 있으며 모델 경로는
`HTI_MODEL_PATH`로 바꿀 수 있다. 모델은 MIDI pitch, 발성 확률, onset을 공동 예측한다.

## 권장 모델 출력

- 프레임 속도: 100 Hz 전후
- pitch resolution: 20 cents 이하
- 별도 voiced/unvoiced 확률
- onset, offset, re-onset 확률
- 모델 확률을 calibration한 confidence

서버의 구조적 segmenter는 연속 pitch와 onset을 adlips의 정수 MIDI note 형식으로 변환한다. 향후 모델이 note event를 직접 출력한다면 별도의 `NoteTranscriber` 포트를 추가하되 HTTP 응답 스키마는 유지한다.

## 학습 파이프라인

`training/`의 보컬 v3 모델은 log-mel 입력에서 MIDI pitch, voiced/unvoiced, onset을
공동 예측한다. 체크포인트의 시간 디코더 설정까지 `PitchTrack` 변환에 적용되며,
PyTorch Export 산출물도 함께 보존한다.

피아노처럼 다성인 악기는 보컬 프레임 라벨과 모델을 재사용하지 않는다. 데이터
매니페스트와 실행 CLI는 공유하되, 88건반 onset/frame/offset 헤드를 가진 별도 모델과
별도 체크포인트를 사용한다.
