"""Install the pinned MediaPipe browser runtime from the npm registry."""
import base64
import hashlib
import io
from pathlib import Path
import tarfile
from urllib.request import urlopen

URL = "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-0.10.32.tgz"
INTEGRITY = "3tiAZnmKloYnRXYoO3dKltTUGnqeCwzC4lV03uY0vCsE+aveJTyEVQyZHOlQGQNsjK+gRHzkf9q08C99Qm2K0Q=="
DESTINATION = Path(__file__).resolve().parents[1] / "frontend" / "mediapipe"
FILES = (
    "vision_bundle.mjs",
    "wasm/vision_wasm_internal.js",
    "wasm/vision_wasm_internal.wasm",
    "wasm/vision_wasm_nosimd_internal.js",
    "wasm/vision_wasm_nosimd_internal.wasm",
)


def main():
    with urlopen(URL, timeout=45) as response:
        archive = response.read(20_000_000)
    digest = base64.b64encode(hashlib.sha512(archive).digest()).decode("ascii")
    if digest != INTEGRITY:
        raise SystemExit("O pacote MediaPipe falhou na verificação de integridade.")

    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as package:
        for name in FILES:
            member = package.extractfile("package/" + name)
            if member is None:
                raise SystemExit(f"Arquivo ausente no pacote MediaPipe: {name}")
            path = DESTINATION / name
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(member.read())
            temporary.replace(path)


if __name__ == "__main__":
    main()
