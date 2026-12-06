#!/bin/bash

# Get ALVR submodule
#git submodule update --init --recursive

# alvr_session's build script reads ALVR's OpenVR headers
git -C ALVR submodule update --init openvr

# Check if Rust is installed
if command -v rustc &> /dev/null; then
    echo "Rust is already installed."
else
    echo "Rust is not installed. Installing..."
    curl --proto '=https' --tlsv1.2 https://sh.rustup.rs -sSf | sh
fi

unset SDKROOT

# Install or update cbindgen
cargo install cbindgen

# Add iOS target 
rustup target add aarch64-apple-ios

rm -rf ALVR/target
rm -rf ALVR/build
rm -rf ALVR/alvr/server

# cbindgen runs inside ALVR, whose rust-toolchain.toml pins another Rust version. Keep the one that
# builds the core, instead of having rustup download the pinned one.
TOOLCHAIN="$(rustup show active-toolchain | cut -d' ' -f1)"

CARGO_TARGET_DIR=ALVR/target cargo build --manifest-path ALVR/Cargo.toml --target=aarch64-apple-ios -p alvr_client_core --profile distribution && \
mkdir -p ALVR/build && \
cd ALVR/alvr/client_core && \
RUSTUP_TOOLCHAIN="$TOOLCHAIN" cbindgen --config cbindgen.toml --crate alvr_client_core --output ../../build/alvr_client_core.h && \
cd ../../../ && \
sh repack_alvr_client.sh
