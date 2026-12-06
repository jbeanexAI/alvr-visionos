# ALVR for Apple visionOS

This repository hosts the platform-specific code for the Apple visionOS client.

## Building

See the [Building](https://github.com/alvr-org/alvr-visionos/wiki/Building) wiki page for detailed instructions.

### ALVR v21 (this branch)

The client core is ALVR v21 (`21.0.0-dev14`): alvr-org/ALVR master at 2945d90e plus the client patches on the
`v21-avp-client` branch of the ALVR repository next to this one (see `.gitmodules`). Development versions only
connect to a streamer built from the same version.

Build the core (needs rustup with the `aarch64-apple-ios` target and cbindgen), then build and run from Xcode:

    git submodule update --init ALVR
    ./build_and_repack.sh

The core is built for iOS with the default Rust toolchain and retagged for visionOS in
`ALVRClient/ALVRClientCore.xcframework`.

