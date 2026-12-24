// swift-tools-version: 6.2
// mlx-zonos3-tts-swift — Zyphra's ZONOS3-Mini (real-time multilingual TTS, 44.1 kHz) on Swift-MLX.
// Zonos3Core is the model (GDN / global-attention latent-MoE backbone, ZAC-1 iSTFT decoder, MECT-B2 speaker encoder);
// Zonos3TextNorm is Zyphra's text normalizer (Rust, linked as a static library: Tools/build_textnorm.sh);
// MLXZonos3TTS is the MLXEngine package on `tts`; zonos3-gates is the parity and validation CLI.
import PackageDescription

let package = Package(
    name: "mlx-zonos3-tts-swift",
    platforms: [.macOS(.v26)],
    products: [
        .library(name: "Zonos3Core", targets: ["Zonos3Core"]),
        .library(name: "MLXZonos3TTS", targets: ["MLXZonos3TTS"]),
        .executable(name: "zonos3-gates", targets: ["zonos3-gates"]),
    ],
    dependencies: [
        // The fleet's fork, as mlx-engine-swift ≥ 0.74.1 uses it (AB-D-0208): two URLs for one package identity is an error.
        .package(url: "https://github.com/xocialize/mlx-swift", from: "0.32.4"),
        .package(url: "https://github.com/xocialize/mlx-engine-swift", from: "0.80.0"),
    ],
    targets: [
        .target(
            name: "Zonos3Core",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
            ],
            path: "Sources/Zonos3Core",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // Built by Tools/build_textnorm.sh, attached to the release. For a local build of it: path: "Artifacts/ZyphraTextNorm.xcframework".
        .binaryTarget(
            name: "CZyphraTextNorm",
            url: "https://github.com/xocialize/mlx-zonos3-tts-swift/releases/download/v0.3.0/ZyphraTextNorm.xcframework.zip",
            checksum: "5603c0de55dfd71c67889c987a53d967ff713dce805dc37829e02580126f5752"
        ),
        .target(
            name: "Zonos3TextNorm",
            dependencies: ["CZyphraTextNorm"],
            path: "Sources/Zonos3TextNorm",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .target(
            name: "MLXZonos3TTS",
            dependencies: [
                "Zonos3Core", "Zonos3TextNorm",
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Sources/MLXZonos3TTS",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "zonos3-gates",
            dependencies: [
                "Zonos3Core", "Zonos3TextNorm", "MLXZonos3TTS",
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLXServeCore", package: "mlx-engine-swift"),
                .product(name: "MLXServeConformance", package: "mlx-engine-swift"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/zonos3-gates",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "MLXZonos3TTSTests",
            dependencies: [
                "Zonos3Core", "Zonos3TextNorm", "MLXZonos3TTS",
                .product(name: "MLXServeConformance", package: "mlx-engine-swift"),
                .product(name: "MLXServeCore", package: "mlx-engine-swift"),
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
            ],
            path: "Tests/MLXZonos3TTSTests"
        ),
    ]
)
