//
//  Extensions/SwiftUI.swift
//

import SwiftUI
import CompositorServices

extension Scene {
  func disablePersistentSystemOverlaysForVisionOS2(shouldDisable: Visibility) -> some Scene {
#if XCODE_BETA_16
    if #available(visionOS 2.0, *) {
      return self.persistentSystemOverlays(shouldDisable)
    } else {
      return self
    }
#else
    return self
#endif
  }

  // Keeps a window from being restored or launched on its own, for windows that only make sense next to the stream.
  func streamCompanionWindowForVisionOS26() -> some Scene {
    if #available(visionOS 26.0, *) {
      return self.restorationBehavior(.disabled).defaultLaunchBehavior(.suppressed)
    } else {
      return self
    }
  }
}

extension View {

  @ViewBuilder
    func newGameControllerSupportForVisionOS2() -> some View {
#if XCODE_BETA_16
        if #available(visionOS 2.0, *) {  // Replace with the actual version where .handlesGameControllerEvents is available
            self.handlesGameControllerEvents(matching: .gamepad)
        } else {
            self
        }
#else
        self
#endif
    }
}
