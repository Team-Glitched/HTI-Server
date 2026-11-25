# Signal-rule audio routing

The recording UI sends `soundKind=AUTO` through Spring to
`POST /api/v1/clips/{clipId}/hti-transform`. The field accepts `AUTO`, `HUMMING`,
or `INSTRUMENT`. For older direct API clients, omission retains HUMMING behavior.
Spring defaults its public recording endpoint to AUTO and always sends the field.

AUTO decodes once, then computes signal features without an additional learned model:

- 4096-sample windows at 22050 Hz, approximately 100 ms hops, including the final window.
- Spectral peak energy grouped into integer harmonics: overtones are not independent notes.
- Residual harmonic evidence, spectral flatness, normalized autocorrelation, active frames,
  sustained multi-pitch runs and attack/decay hints across the entire recording.
- Strong multi-pitch evidence → Basic Pitch. Clear decaying, narrow-spectrum tones → Basic Pitch.
  A predominantly single harmonic structure with periodicity → HTI.
- Ambiguous results → Basic Pitch, labeled UNCERTAIN; this preserves the possibility of polyphony.
  Silence, DC-only signals and invalid input are rejected before inference.

`routing` includes the selected engine, kind, a user-readable reason, rule version and diagnostic
metrics. Metrics are heuristic measurements, not calibrated probabilities. The selected engine
runs once; a Basic Pitch failure returns 503 and never triggers HTI as a fallback. JSON download
preserves the routing metadata. The pre-existing `/api/v1/audio-analysis` API keeps explicit sound kinds.

## Hosting

Use the existing HTI environment and isolate Basic Pitch's ONNX inference in its own Python process.
The Docker build now includes that worker by default (`HTI_INSTALL_BASIC_PITCH=1`). It is installed
into `/opt/basic-pitch`, separately from PyTorch/HTI. To run on the host:

```sh
python3.11 -m venv .venv-basic-pitch
sh app/models/basic_pitch/install-basic-pitch.sh .venv-basic-pitch/bin/python
HTI_BASIC_PITCH_PYTHON="$PWD/.venv-basic-pitch/bin/python" .venv/bin/python -m uvicorn app.main:app --port 8000
```

Keep the inference API internal to Spring; Spring owns user/project authorization. Retain the current
HTI checkpoint's non-commercial research/evaluation conditions. This work does not establish commercial
rights or deploy to a hosting provider. A new production Docker image build was not executed; local
inference used the actual HTI checkpoint and an isolated Basic Pitch 0.4.0 ONNX worker.

## Validation and limitations

59 Python unit/API tests pass. Cases cover strong harmonics, successive notes, major/minor chords,
a chord after a long monophonic intro, a final 160 ms chord, decaying notes, silence, DC, invalid values,
noise, a missing worker and exactly one selected inference path.

Three development recordings from [MTG-QBH](https://www.upf.edu/web/mtg/mtg-qbh)
(q1/q10/q100) were used while adjusting thresholds: two route to HTI, one remains UNCERTAIN.
Three additional recordings selected by sorted filename (q101/q102/q103), after fixing the thresholds,
also give two HTI and one UNCERTAIN. A real solo piano excerpt from the
[librosa examples](https://librosa.org/doc/main/recordings.html), The Piano Lady / Lena Orsa's
“Pistachio Ice Cream Ragtime”, remains UNCERTAIN and uses Basic Pitch. Do not interpret this small check
as population accuracy. Dataset audio is used only locally, not redistributed in the repository.

Spring→Python integration returned 33 events for q1, 44 for q100 through Basic Pitch, and 61 for an
8-second piano excerpt. A browser MediaRecorder test stream verified automatic chord extraction,
editing and saving through Spring. Frontend/Spring validation is documented in the frontend's
`AUTO_MIDI_ROUTING.md` alongside the complete conversion + chord recommendation diagram.

Rules cannot reliably identify the source of a sustained single instrument tone, separate octave-related
fundamentals from harmonics, or distinguish all reverb, vocal transitions and mixtures. Explicit overrides
remain available. Transcription itself is imperfect: an octave error in synthetic HTI input and an extra
low event from Basic Pitch were observed. Input routing success is distinct from note accuracy.
