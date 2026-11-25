# 자체 신경망 모델 연결 지점

현재 서버는 `app/models/hti_vocal/weights/humtrans-max-v4-factorized/vocal-v4-final.pt`가 있고
PyTorch를 사용할 수 있으면 `NeuralPitchExtractor`를 기본 사용한다. 체크포인트에는
시간 디코더 설정과 검증셋에서 고른 임계값, 선택적으로 발성 보정기(`voicingRefiner`)와
옥타브 융합(`octaveFusion`) 설정이 들어 있다.
모델을 불러올 수 없거나
`HTI_PITCH_ENGINE=yin`을 지정하면 `YinPitchExtractor`로 되돌아간다. API와 JSON 계약은
두 엔진에서 동일하다.

## 구현해야 하는 인터페이스

`app/pipeline/types.py`의 `PitchExtractor`를 구현한다.

```python
class CustomPitchExtractor:
    name = "hti-neural-v1"

    def extract(self, audio: AudioBuffer) -> PitchTrack:
        ...
```

추출기는 잡음이 제거된 오디오를 받는다(잡음 제거는 파이프라인의 앞 단계). `HtiVocal(추출기, NoteBuilder())`로
감싸 파이프라인의 허밍 분기로 쓴다.

각 `PitchFrame`에는 다음 정보가 필요하다.

- `time_seconds`: 프레임 시작 시간
- `midi_pitch`: 연속 MIDI pitch 또는 무성 구간의 `None`
- `confidence`: 0~1
- `rms`: 해당 프레임의 음량
- `onset`: 같은 음 재발음을 포함한 note onset 여부

구현은 `app/tool/hti_vocal.py`에 있으며 모델 경로는
`HTI_MODEL_PATH`로 바꿀 수 있다. 모델은 MIDI pitch, 발성 확률, onset을 공동 예측한다.

## 권장 모델 출력

- 프레임 속도: 100 Hz 전후
- pitch resolution: 20 cents 이하
- 별도 voiced/unvoiced 확률
- onset, offset, re-onset 확률
- 모델 확률을 calibration한 confidence

서버의 구조적 segmenter는 연속 pitch와 onset을 adlips의 정수 MIDI note 형식으로 변환한다. 향후 모델이 note event를 직접 출력한다면 별도의 `NoteTranscriber` 포트를 추가하되 HTTP 응답 스키마는 유지한다.

## 모델 코드와 학습

체크포인트를 읽고 실행하는 데 필요한 코드는 `app/models/hti_vocal/`에 있다.

- `config.py` · 체크포인트의 `config`(특징·모델 하이퍼파라미터) 스키마
- `model.py` · 보컬 v4 신경망 구조
- `features.py` · log-mel 입력 특징
- `sequence_decoder.py`, `voicing_refiner.py`, `octave_fusion.py` · 체크포인트에 저장된 후처리
- `periodicity.py`, `yin_track.py` · YIN 주기성·음높이 보조 신호

학습·평가 파이프라인은 [HTI-Training](https://github.com/Team-Glitched/HTI-Training)에 있으며
이 모듈을 그대로 가져다 쓴다. 서버에는 운영에 쓰는 v4 구조만 있으므로, 다른 구조(v1~v3 등)를
학습할 때는 학습 저장소에 그 구조를 둔다. 모델 구조나 후처리를 바꾸면 기존 운영 체크포인트가
그대로 로드되는지 먼저 확인하고, 학습 저장소가 고정한 서버 커밋을 갱신한다.

피아노처럼 다성인 악기는 보컬 프레임 라벨과 모델을 재사용하지 않는다. 현재 악기 입력은
Basic Pitch 워커(`app/models/basic_pitch/`)가 처리한다.
