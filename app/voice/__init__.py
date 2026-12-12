"""Voice (Stage 7): speech in (faster-whisper) and speech out (Piper), both on the CPU."""


class VoiceError(Exception):
    """A voice problem with a message the user can act on (missing model, no microphone...)."""


class RecordingCancelled(VoiceError):
    """Ctrl+C while recording: nothing is sent to the assistant."""


class ListenTimeout(VoiceError):
    """Hands-free listening heard nobody speak for a while."""
