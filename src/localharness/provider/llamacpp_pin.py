"""The pinned llama.cpp build: its release tag and, per variant, each archive as (name, bytes, sha256)."""
# unverified: no attestation was checked
TAG = "b13368"
ARCHIVES = {
    "cuda-12.8-x64": (
        ("llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz", 242645820, "ded84158a9ea5af84349398dee449a17ab266584a2aa77ddfd1cf8dd7729cf82"),
        ("cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz", 594379620, "c9bd3c9415eecbd5295e160845264d153e6715977be83b3469130d2900f5bc22"),
    ),
    "cuda-13.5-x64": (
        ("llama-b13368-bin-ubuntu-cuda-13.5-x64.tar.gz", 227579048, "5e02a5c20816617e12a1a80bccb28adb796effd60a277280bedece458d7f3ebd"),
        ("cudart-llama-b13368-bin-ubuntu-cuda-13.5-x64.tar.gz", 444080035, "23b3f4a151e762dc15690450a4504b6d0e32cce441a6b6fbe9ae9c5cb3cb875d"),
    ),
    "cuda-13.5-arm64": (
        ("llama-b13368-bin-ubuntu-cuda-13.5-arm64.tar.gz", 222838975, "0fbf1afb636afa30ec80a8b9c2befd03c2a1e73d4fa9ebd3778fa2d69ff2242e"),
        ("cudart-llama-b13368-bin-ubuntu-cuda-13.5-arm64.tar.gz", 559874467, "256a0f9dd41147b7d6cee13a6f949b3d6a3500123a3b187695cec4566cb3257d"),
    ),
    "vulkan-x64": (
        ("llama-b13368-bin-ubuntu-vulkan-x64.tar.gz", 29003767, "cf3808175fe69d93f2b5283a9585638603cb61a7b4e6bb7e03fc2f8994ebddd5"),
    ),
    "vulkan-arm64": (
        ("llama-b13368-bin-ubuntu-vulkan-arm64.tar.gz", 24392530, "fc115b1915440b027e787cbeb323afca71c79f461ac3e264f0df744b0c4f31be"),
    ),
    "macos-arm64": (
        ("llama-b13368-bin-macos-arm64.tar.gz", 17629551, "615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c"),
    ),
}
