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

### DIY eye-tracked foveated encoding

visionOS doesn't give apps the user's gaze. With **DIY Eye-Tracked Foveated Encoding** (Advanced Settings, off by
default), the client sends the gaze read by the ALVR eye tracking broadcast as ALVR's combined eye gaze, and the
streamer moves the sharp center of foveated encoding there.

- Headset: RealityKit renderer, and the ALVR broadcast started from Control Center (long press View Recording).
- Streamer: Video > Foveated encoding on; Headset > Face tracking on, with Eye-tracked foveated encoding on (SteamVR
  restart) and Eye tracking OSC override off. Turn Social presence off unless the headset's eye gaze should also go to
  VRChat or VRCFaceTracking.
