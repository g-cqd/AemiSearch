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
    .package(url: "https://github.com/g-cqd/Aemi.git", revision: "18e5b940fbde1cbcd013581d7f8c0a50d9400ce6")
]

let package = Package(
    name: "AemiSearch",
    platforms: [.macOS(.v15), .iOS(.v18), .tvOS(.v18), .watchOS(.v11), .visionOS(.v2)],
    products: [
        .library(name: "AemiSearch", targets: ["AemiSearch"])
    ],
    dependencies: packageDependencies,
    targets: [
        .target(
            name: "AemiSearch",
            dependencies: [
                .product(name: "AemiInterner", package: "Aemi"), .product(name: "AemiKernel", package: "Aemi"),
                .product(name: "AemiKernels", package: "Aemi"),
                .product(name: "AemiText", package: "Aemi")
            ],
            swiftSettings: kernelSettings
        ),
        .testTarget(name: "AemiSearchTests", dependencies: ["AemiSearch"], swiftSettings: strictSettings)
    ]
)

if Context.environment["AEMISEARCH_DEV"] != nil {
    package.targets.append(
        .executableTarget(name: "AemiSearchBench", dependencies: ["AemiSearch"], path: "Benchmarks/AemiSearchBench")
    )
}
