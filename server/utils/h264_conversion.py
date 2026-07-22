import subprocess
import os

FFMPEG_BIN = os.environ.get("FFMPEG_BIN", "ffmpeg")

# ----------  convert to browser-playable H.264 ----------
def get_available_encoders():
    """Return a list of available FFmpeg encoders."""
    result = subprocess.run(
        [FFMPEG_BIN, "-encoders"],
        capture_output=True,
        text=True
    )
    return result.stdout

def _encoder_works(encoder):
    """Test-encode a throwaway frame to confirm the encoder actually runs (not just compiled in)."""
    result = subprocess.run(
        [
            FFMPEG_BIN, "-y",
            "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1",
            "-c:v", encoder,
            "-frames:v", "1",
            "-f", "null", "-"
        ],
        capture_output=True,
        text=True
    )
    return result.returncode == 0

def detect_best_h264_encoder():
    """Pick the fastest H.264 encoder that is both listed and actually usable."""
    encoders = get_available_encoders()
    print(encoders)

    priority = [
        "h264_videotoolbox",  # macOS hardware
        "h264_nvenc",         # NVIDIA GPU
        "h264_qsv",           # Intel Quick Sync
        "h264_amf",           # AMD GPU
        "libx264"             # CPU fallback
    ]

    for encoder in priority:
        if encoder in encoders and _encoder_works(encoder):
            return encoder

    raise RuntimeError("No working H.264 encoder found in ffmpeg")

def convert_to_h264(input_path, output_path):
    encoder = detect_best_h264_encoder()
    print(encoder)
    print(f"Using encoder: {encoder}")

    cmd = [
        FFMPEG_BIN, "-y",
        "-i", input_path,
        "-c:v", encoder,
        "-b:v", "5M",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        output_path
    ]

    subprocess.run(cmd, check=True)
    os.remove(input_path)
    return
