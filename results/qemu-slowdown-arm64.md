| Filter | Size | Backend | real arm64 (ms) | QEMU (ms) | QEMU slowdown |
|---|---:|---|---:|---:|---:|
| Bilinear resize (1.5× upscale) | 256×256 | NEON | 0.120 | 1.925 | 16.0× |
| Bilinear resize (1.5× upscale) | 256×256 | NEON+OpenMP | 0.035 | 1.029 | 29.2× |
| Bilinear resize (1.5× upscale) | 256×256 | plain C++ | 0.257 | 3.503 | 13.6× |
| Bilinear resize (1.5× upscale) | 512×512 | NEON | 0.478 | 7.273 | 15.2× |
| Bilinear resize (1.5× upscale) | 512×512 | NEON+OpenMP | 0.129 | 3.517 | 27.2× |
| Bilinear resize (1.5× upscale) | 512×512 | plain C++ | 1.033 | 13.820 | 13.4× |
| Bilinear resize (1.5× upscale) | 1024×1024 | NEON | 1.935 | 28.319 | 14.6× |
| Bilinear resize (1.5× upscale) | 1024×1024 | NEON+OpenMP | 0.517 | 13.205 | 25.6× |
| Bilinear resize (1.5× upscale) | 1024×1024 | plain C++ | 4.122 | 54.915 | 13.3× |
| Bilinear resize (1.5× upscale) | 2048×2048 | NEON | 8.092 | 112.429 | 13.9× |
| Bilinear resize (1.5× upscale) | 2048×2048 | NEON+OpenMP | 2.151 | 51.787 | 24.1× |
| Bilinear resize (1.5× upscale) | 2048×2048 | plain C++ | 16.631 | 220.501 | 13.3× |
| Gaussian blur (σ=2, 13 taps) | 256×256 | NEON | 0.154 | 8.036 | 52.1× |
| Gaussian blur (σ=2, 13 taps) | 256×256 | NEON+OpenMP | 0.045 | 3.774 | 84.3× |
| Gaussian blur (σ=2, 13 taps) | 256×256 | plain C++ | 1.194 | 14.573 | 12.2× |
| Gaussian blur (σ=2, 13 taps) | 512×512 | NEON | 0.618 | 32.009 | 51.8× |
| Gaussian blur (σ=2, 13 taps) | 512×512 | NEON+OpenMP | 0.171 | 14.487 | 84.5× |
| Gaussian blur (σ=2, 13 taps) | 512×512 | plain C++ | 4.777 | 58.175 | 12.2× |
| Gaussian blur (σ=2, 13 taps) | 1024×1024 | NEON | 2.504 | 127.703 | 51.0× |
| Gaussian blur (σ=2, 13 taps) | 1024×1024 | NEON+OpenMP | 0.667 | 55.906 | 83.8× |
| Gaussian blur (σ=2, 13 taps) | 1024×1024 | plain C++ | 19.107 | 236.009 | 12.4× |
| Gaussian blur (σ=2, 13 taps) | 2048×2048 | NEON | 13.232 | 504.935 | 38.2× |
| Gaussian blur (σ=2, 13 taps) | 2048×2048 | NEON+OpenMP | 3.440 | 224.048 | 65.1× |
| Gaussian blur (σ=2, 13 taps) | 2048×2048 | plain C++ | 81.199 | 942.367 | 11.6× |
| Sobel magnitude | 256×256 | NEON | 0.056 | 3.059 | 54.3× |
| Sobel magnitude | 256×256 | NEON+OpenMP | 0.016 | 1.523 | 95.8× |
| Sobel magnitude | 256×256 | plain C++ | 0.211 | 2.798 | 13.3× |
| Sobel magnitude | 512×512 | NEON | 0.218 | 11.873 | 54.4× |
| Sobel magnitude | 512×512 | NEON+OpenMP | 0.058 | 5.556 | 96.6× |
| Sobel magnitude | 512×512 | plain C++ | 0.857 | 11.227 | 13.1× |
| Sobel magnitude | 1024×1024 | NEON | 0.875 | 46.100 | 52.7× |
| Sobel magnitude | 1024×1024 | NEON+OpenMP | 0.225 | 21.041 | 93.7× |
| Sobel magnitude | 1024×1024 | plain C++ | 3.410 | 44.845 | 13.2× |
| Sobel magnitude | 2048×2048 | NEON | 3.434 | 174.801 | 50.9× |
| Sobel magnitude | 2048×2048 | NEON+OpenMP | 0.897 | 82.167 | 91.6× |
| Sobel magnitude | 2048×2048 | plain C++ | 13.643 | 179.422 | 13.2× |
