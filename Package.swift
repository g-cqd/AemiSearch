// swift-tools-version: 6.4
import PackageDescription

let strictSettings: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .treatAllWarnings(as: .error),
    .enableUpcomingFeature("ExistentialAny"),
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("InternalImportsByDefault"),
    .enableUpcomingFeature("MemberImportVisibility")
]

let kernelSettings: [SwiftSetting] = strictSettings + [.strictMemorySafety()]

let packageDependencies: [Package.Dependency] = [
    .package(url: "https://github.com/g-cqd/Aemi.git", from: "0.1.13")
]

let package = Package(
    name: "AemiSearch",
    platforms: [.macOS(.v15), .iOS(.v18), .tvOS(.v18), .watchOS(.v11), .visionOS(.v2)],
    products: [
        .library(name: "AemiVector", targets: ["AemiVector"]),
        .library(name: "AemiSearch", targets: ["AemiSearch"])
    ],
    dependencies: packageDependencies,
    targets: [
        .target(
            name: "AemiVector",
            dependencies: [
                .product(name: "AemiKernel", package: "Aemi"),
                .product(name: "AemiKernels", package: "Aemi")
            ],
            swiftSettings: kernelSettings
        ),
        .target(
            name: "AemiSearch",
            dependencies: [
                "AemiVector",
                .product(name: "AemiInterner", package: "Aemi"),
                .product(name: "AemiKernel", package: "Aemi"),
                .product(name: "AemiKernels", package: "Aemi"),
                .product(name: "AemiText", package: "Aemi")
            ],
            swiftSettings: kernelSettings
        ),
        .testTarget(
            name: "AemiVectorTests",
            dependencies: [
                "AemiVector",
                .product(name: "AemiKernel", package: "Aemi"),
                .product(name: "AemiKernels", package: "Aemi")
            ],
            swiftSettings: strictSettings
        ),
        .testTarget(name: "AemiSearchTests", dependencies: ["AemiSearch", "AemiVector"], swiftSettings: strictSettings)
    ]
)

if Context.environment["AEMISEARCH_DEV"] != nil {
    package.targets.append(
        .executableTarget(
            name: "AemiSearchBench",
            dependencies: ["AemiSearch", "AemiVector"],
            path: "Benchmarks/AemiSearchBench"
        )
    )
}
