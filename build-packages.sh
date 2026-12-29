#!/bin/sh
# Build AppImage + deb + rpm via Tauri bundler; Flatpak manifest in flatpak/.
set -e
cd "$(dirname "$0")/src-tauri"
cargo tauri build --bundles appimage,deb,rpm
echo "Flatpak: flatpak-builder --user --install --force-clean build-dir flatpak/com.onemoreapp.omarealsearch.yml"
