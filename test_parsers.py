"""Dependency-free smoke tests for dataset filename parsing."""

from pathlib import Path

from emotion_recognition import identify_recording


def check(filename: str, emotion: str, speaker: str, dataset: str) -> None:
    result = identify_recording(Path(filename))
    assert result is not None
    assert result.emotion == emotion
    assert result.speaker == speaker
    assert result.dataset == dataset


def main() -> None:
    check(
        "03-01-05-01-01-01-24.wav",
        "angry",
        "ravdess_actor_24",
        "ravdess",
    )
    check("OAF_back_angry.wav", "angry", "tess_oaf", "tess")
    check("YAF_book_ps.wav", "surprised", "tess_yaf", "tess")
    check("03a01Fa.wav", "happy", "emodb_speaker_03", "emodb")
    check("16b10Wb.wav", "angry", "emodb_speaker_16", "emodb")
    assert identify_recording(Path("unknown.wav")) is None
    print("All filename parser tests passed.")


if __name__ == "__main__":
    main()
