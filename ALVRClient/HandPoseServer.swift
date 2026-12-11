//
//  HandPoseServer.swift
//
//  Streams head-relative hand poses to the PC's controller drift monitor (tools/drift-monitor), which compares them
//  with the Lighthouse controllers strapped to the hands to catch Space Calibrator drift. It only reads the hand
//  tracking that already runs: nothing here changes what ALVR sends, and the hands don't become SteamVR controllers
//  because of it. Samples are built only while a client is connected.
//
//  GET  /              endpoint list
//  GET  /status        server state and stream rate
//  GET  /hands.json    latest sample
//  GET  /hands         JSON lines: a sample whenever a hand anchor updated, at most ?hz=30 (1-90) per second, and
//                      the latest sample again after 1 s without updates so the client can tell the stream is alive
//  GET  /anchors       changes to the transform that ties SteamVR's origin to visionOS's world (?since=SEQ for newer
//                      ones only): {"count": N, "now": unix, "events": [{"seq", "t", "kind", "tracked", "anchor",
//                      "origin": [x, y, z, qw, qx, qy, qz], "origin_yaw_deg", "origin_move_cm", "origin_turn_deg",
//                      "head_shift_cm": [x, y, z], "head_turn_deg"}]}. kind is update (visionOS moved the origin anchor
//                      and SteamVR followed), new_origin, reset (triple crown press), untracked, initial or
//                      playspace_reset. head_shift_cm is how far the HMD jumped in SteamVR space, which Lighthouse
//                      devices calibrated by Space Calibrator don't follow.
//
//  A sample (one line):
//    {"v": 1, "seq": 12, "sent": 1765000000.051, "head_offset": [x, y, z],
//     "left": {"t": 1765000000.034, "tracked": true, "head_tracked": true,
//              "confidence": {"tracked_joints": 25, "joints": 27, "key_joints": true, "fidelity": "high"},
//              "wrist": [x, y, z, qw, qx, qy, qz], "forearm_wrist": [...], "palm": [...]},
//     "right": null}
//  t is the headset's Unix time at the hand anchor's timestamp. Poses are inverse(device anchor at t) * joint, in ARKit
//  axes (meters, +Y up, -Z forward), the convention of an OpenVR head frame. The palm is OpenXR's (midway between the
//  middle metacarpal and knuckle) with the wrist joint's orientation. key_joints says whether the wrist, forearm wrist,
//  middle metacarpal and middle knuckle are all tracked; fidelity needs visionOS 26. ALVR reports the HMD at
//  head_offset from the device anchor (the mean of the two eye positions, in device axes). A hand that isn't tracked,
//  or whose device anchor couldn't be found, has no poses.
//

import ARKit
import Foundation
import Network
import QuartzCore
import simd

final class HandPoseServer {
    static let shared = HandPoseServer()
    static let port: UInt16 = 9965
    static let bonjourType = "_alvrhands._tcp"
    static let keyJoints: [HandSkeleton.JointName] = [.wrist, .forearmWrist, .middleFingerMetacarpal, .middleFingerKnuckle]

    private struct LatestHand {
        let anchor: HandAnchor
        let worldTracking: WorldTrackingProvider
    }

    private struct StreamState {
        let minInterval: Double
        var leftTimestamp: TimeInterval = -1
        var rightTimestamp: TimeInterval = -1
        var lastSentAt: CFTimeInterval = 0
    }

    private let queue = DispatchQueue(label: "alvr.hand.pose.server")
    private let lock = NSLock()
    private var listener: NWListener?
    private var left: LatestHand?
    private var right: LatestHand?
    private var headOffset = simd_float3()
    private var streams = 0
    private var sentCount = 0
    private var sendTimes: [CFTimeInterval] = []
    private var sequence = 0
    private let startTime = CACurrentMediaTime()
    private var originEvents: [[String: Any]] = []
    private var originEventCount = 0
    private static let maxOriginEvents = 500

    var isRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return listener != nil
    }

    func start() {
        lock.lock()
        defer { lock.unlock() }
        guard listener == nil else { return }

        do {
            let tcpOptions = NWProtocolTCP.Options()
            tcpOptions.noDelay = true
            let parameters = NWParameters(tls: nil, tcp: tcpOptions)
            parameters.allowLocalEndpointReuse = true
            let newListener = try NWListener(using: parameters, on: NWEndpoint.Port(rawValue: Self.port)!)
            newListener.service = NWListener.Service(name: "ALVR Hand Poses", type: Self.bonjourType)
            newListener.newConnectionHandler = { [weak self] connection in
                self?.accept(connection)
            }
            newListener.stateUpdateHandler = { [weak self] state in
                print("HandPoseServer:", state)
                if case .failed = state {
                    self?.stop()
                }
            }
            newListener.start(queue: queue)
            listener = newListener
        } catch {
            print("HandPoseServer failed to start:", error)
        }
    }

    func stop() {
        lock.lock()
        let oldListener = listener
        listener = nil
        left = nil
        right = nil
        lock.unlock()
        oldListener?.cancel()
    }

    /// Keeps the newest anchor of each hand, with the world tracking provider that can place the head at its time.
    func record(_ anchor: HandAnchor, worldTracking: WorldTrackingProvider) {
        lock.lock()
        defer { lock.unlock() }
        guard listener != nil else { return }
        if anchor.chirality == .left {
            left = LatestHand(anchor: anchor, worldTracking: worldTracking)
        } else {
            right = LatestHand(anchor: anchor, worldTracking: worldTracking)
        }
    }

    /// Where ALVR puts the HMD relative to the device anchor, in device axes.
    func setHeadOffset(_ offset: simd_float3) {
        lock.lock()
        headOffset = offset
        lock.unlock()
    }

    // MARK: - SteamVR origin changes

    /// Records a change to the transform that ties SteamVR's origin to visionOS's world. `head` is the device anchor at
    /// that moment, if tracked. Kept whether or not the server is running, so a client that connects later sees the
    /// history. Updates that move the origin less than 1 mm and 0.05 degrees are dropped.
    func recordOriginChange(_ kind: String, anchorID: UUID?, tracked: Bool, from old: simd_float4x4,
                            to new: simd_float4x4, head: simd_float4x4?) {
        let move = Double(simd_distance(old.columns.3, new.columns.3))
        let turn = Self.angleDegrees(old, new)
        if kind == "update" && move < 0.001 && turn < 0.05 {
            return
        }
        var event: [String: Any] = [
            "t": Date().timeIntervalSince1970,
            "kind": kind,
            "tracked": tracked,
            "origin": Self.pose(new),
            "origin_yaw_deg": Self.finite(Self.yawDegrees(new)),
            "origin_move_cm": Self.finite(move * 100),
            "origin_turn_deg": Self.finite(turn),
        ]
        if let anchorID {
            event["anchor"] = String(anchorID.uuidString.prefix(8))
        }
        if let head {
            let before = old.inverse * head
            let after = new.inverse * head
            let shift = (after.columns.3 - before.columns.3) * 100
            event["head_shift_cm"] = [shift.x, shift.y, shift.z].map { Self.finite(Double($0)) }
            event["head_turn_deg"] = Self.finite(Self.angleDegrees(before, after))
        }
        lock.lock()
        originEventCount += 1
        event["seq"] = originEventCount
        originEvents.append(event)
        if originEvents.count > Self.maxOriginEvents {
            originEvents.removeFirst(originEvents.count - Self.maxOriginEvents)
        }
        lock.unlock()
        print("SteamVR origin \(kind): moved \(move * 100) cm, turned \(turn) deg")
    }

    private func originLog(since: Int) -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        return [
            "count": originEventCount,
            "now": Date().timeIntervalSince1970,
            "events": originEvents.filter { ($0["seq"] as? Int ?? 0) > since },
        ]
    }

    private static func angleDegrees(_ a: simd_float4x4, _ b: simd_float4x4) -> Double {
        let q = simd_quaternion(a).inverse * simd_quaternion(b)
        return Double(2 * acos(min(1, abs(q.real)))) * 180 / .pi
    }

    /// Heading of the transform's forward (-Z) axis about +Y.
    private static func yawDegrees(_ m: simd_float4x4) -> Double {
        let forward = -m.columns.2
        return Double(atan2(-forward.x, -forward.z)) * 180 / .pi
    }

    private static func finite(_ value: Double) -> Double {
        value.isFinite ? (value * 1000).rounded() / 1000 : 0
    }

    // MARK: - Samples

    private func latestHands() -> (left: LatestHand?, right: LatestHand?, headOffset: simd_float3) {
        lock.lock()
        defer { lock.unlock() }
        return (left, right, headOffset)
    }

    /// One sample as a JSON line. Runs on `queue`.
    private func sampleLine(_ hands: (left: LatestHand?, right: LatestHand?, headOffset: simd_float3)) -> Data? {
        let now = Date().timeIntervalSince1970
        let clockOffset = now - CACurrentMediaTime()
        sequence += 1
        let offset = hands.headOffset
        let sample: [String: Any] = [
            "v": 1,
            "seq": sequence,
            "sent": now,
            "head_offset": [Double(offset.x), Double(offset.y), Double(offset.z)].map { $0.isFinite ? $0 : 0 },
            "left": hands.left.map { describe($0, clockOffset: clockOffset) } ?? NSNull(),
            "right": hands.right.map { describe($0, clockOffset: clockOffset) } ?? NSNull(),
        ]
        guard JSONSerialization.isValidJSONObject(sample),
              var line = try? JSONSerialization.data(withJSONObject: sample, options: [.sortedKeys]) else {
            return nil
        }
        line.append(UInt8(ascii: "\n"))
        return line
    }

    private func describe(_ hand: LatestHand, clockOffset: Double) -> [String: Any] {
        let anchor = hand.anchor
        var description: [String: Any] = [
            "t": anchor.timestamp + clockOffset,
            "tracked": anchor.isTracked,
        ]
        guard anchor.isTracked else { return description }
        guard let device = hand.worldTracking.queryDeviceAnchor(atTimestamp: anchor.timestamp),
              device.trackingState == .tracked else {
            description["head_tracked"] = false
            return description
        }
        description["head_tracked"] = true

        let headFromHand = device.originFromAnchorTransform.inverse * anchor.originFromAnchorTransform
        var confidence: [String: Any] = [:]
        if let skeleton = anchor.handSkeleton {
            let joints = HandSkeleton.JointName.allCases
            confidence["joints"] = joints.count
            confidence["tracked_joints"] = joints.filter { skeleton.joint($0).isTracked }.count
            confidence["key_joints"] = Self.keyJoints.allSatisfy { skeleton.joint($0).isTracked }
            let wrist = headFromHand * skeleton.joint(.wrist).anchorFromJointTransform
            let forearmWrist = headFromHand * skeleton.joint(.forearmWrist).anchorFromJointTransform
            let metacarpal = headFromHand * skeleton.joint(.middleFingerMetacarpal).anchorFromJointTransform
            let knuckle = headFromHand * skeleton.joint(.middleFingerKnuckle).anchorFromJointTransform
            var palm = wrist
            palm.columns.3 = (metacarpal.columns.3 + knuckle.columns.3) * 0.5
            description["wrist"] = Self.pose(wrist)
            description["forearm_wrist"] = Self.pose(forearmWrist)
            description["palm"] = Self.pose(palm)
        } else {
            confidence["key_joints"] = false
            description["wrist"] = Self.pose(headFromHand)
        }
#if XCODE_BETA_26
        if #available(visionOS 26.0, *) {
            confidence["fidelity"] = anchor.fidelity == .high ? "high" : "nominal"
        }
#endif
        description["confidence"] = confidence
        return description
    }

    /// [x, y, z, qw, qx, qy, qz], or null if the transform isn't finite.
    private static func pose(_ m: simd_float4x4) -> Any {
        let q = simd_quaternion(m)
        let values = [m.columns.3.x, m.columns.3.y, m.columns.3.z, q.real, q.imag.x, q.imag.y, q.imag.z].map { Double($0) }
        guard values.allSatisfy({ $0.isFinite }) else { return NSNull() }
        return values.map { ($0 * 1e6).rounded() / 1e6 }
    }

    // MARK: - HTTP

    private func accept(_ connection: NWConnection) {
        connection.stateUpdateHandler = { state in
            switch state {
            case .failed, .cancelled:
                connection.stateUpdateHandler = nil
            default:
                break
            }
        }
        connection.start(queue: queue)
        receiveRequest(on: connection, buffer: Data())
    }

    private func receiveRequest(on connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 16384) { [weak self] data, _, isComplete, error in
            guard let self else {
                connection.cancel()
                return
            }
            var buffer = buffer
            if let data {
                buffer.append(data)
            }
            if let headerEnd = buffer.range(of: Data("\r\n\r\n".utf8)) {
                let head = String(decoding: buffer[buffer.startIndex..<headerEnd.lowerBound], as: UTF8.self)
                self.handle(head: head, on: connection)
            } else if error != nil || isComplete || buffer.count > 65536 {
                connection.cancel()
            } else {
                self.receiveRequest(on: connection, buffer: buffer)
            }
        }
    }

    private func handle(head: String, on connection: NWConnection) {
        let requestLine = head.components(separatedBy: "\r\n").first ?? ""
        let parts = requestLine.split(separator: " ")
        guard parts.count >= 2, let components = URLComponents(string: String(parts[1])) else {
            respond(connection, status: "400 Bad Request", text: "bad request\n")
            return
        }
        var query: [String: String] = [:]
        for item in components.queryItems ?? [] {
            query[item.name] = item.value ?? ""
        }

        switch (String(parts[0]), components.path) {
        case ("GET", "/"):
            respond(connection, text: """
                ALVR hand pose server
                GET  /status
                GET  /hands.json
                GET  /hands       (?hz=30)
                GET  /anchors     (?since=SEQ)

                """)
        case ("GET", "/status"):
            respondJSON(connection, status())
        case ("GET", "/anchors"):
            respondJSON(connection, originLog(since: Int(query["since"] ?? "") ?? 0))
        case ("GET", "/hands.json"):
            let hands = latestHands()
            guard hands.left != nil || hands.right != nil, let line = sampleLine(hands) else {
                respond(connection, status: "503 Service Unavailable", text: "no hand anchors yet; hand tracking runs while streaming\n")
                return
            }
            respond(connection, contentType: "application/json", body: line)
        case ("GET", "/hands"):
            let hz = min(max(Double(query["hz"] ?? "") ?? 30.0, 1.0), 90.0)
            streamHands(on: connection, minInterval: 1.0 / hz)
        default:
            respond(connection, status: "404 Not Found", text: "not found\n")
        }
    }

    private func status() -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        let now = CACurrentMediaTime()
        var sendRate = 0.0
        if sendTimes.count >= 2, let first = sendTimes.first, let last = sendTimes.last, last > first, now - last < 2 {
            sendRate = Double(sendTimes.count - 1) / (last - first)
        }
        var handAges: [String: Any] = [:]
        for (name, hand) in [("left", left), ("right", right)] {
            if let hand {
                handAges[name] = ["age_s": now - hand.anchor.timestamp, "tracked": hand.anchor.isTracked]
            }
        }
        let info = Bundle.main.infoDictionary ?? [:]
        return [
            "port": Int(Self.port),
            "uptime_s": now - startTime,
            "streams": streams,
            "samples_sent": sentCount,
            "send_hz": sendRate,
            "hands": handAges,
            "origin_changes": originEventCount,
            "app_version": "\(info["CFBundleShortVersionString"] ?? "?") (\(info["CFBundleVersion"] ?? "?"))",
            "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
        ]
    }

    private func streamHands(on connection: NWConnection, minInterval: Double) {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
        connection.send(content: Data(header.utf8), completion: .contentProcessed { [weak self] error in
            guard let self, error == nil else {
                connection.cancel()
                return
            }
            self.lock.lock()
            self.streams += 1
            self.lock.unlock()
            self.sendHands(on: connection, stream: StreamState(minInterval: minInterval))
        })
    }

    /// Sends a sample once per `minInterval` if either hand has a newer anchor than the last one sent, or after 1 s
    /// without one. A slow client holds up its own loop only.
    private func sendHands(on connection: NWConnection, stream: StreamState) {
        guard isRunning else {
            endStream(connection)
            return
        }
        let now = CACurrentMediaTime()
        let hands = latestHands()
        let leftTimestamp = hands.left?.anchor.timestamp ?? -1
        let rightTimestamp = hands.right?.anchor.timestamp ?? -1
        let fresh = leftTimestamp > stream.leftTimestamp || rightTimestamp > stream.rightTimestamp
        guard now - stream.lastSentAt >= stream.minInterval * 0.8, fresh || now - stream.lastSentAt >= 1.0,
              let line = sampleLine(hands) else {
            queue.asyncAfter(deadline: .now() + stream.minInterval * 0.5) { [weak self] in
                self?.sendHands(on: connection, stream: stream)
            }
            return
        }
        var next = stream
        next.leftTimestamp = leftTimestamp
        next.rightTimestamp = rightTimestamp
        next.lastSentAt = now
        connection.send(content: line, completion: .contentProcessed { [weak self] error in
            guard let self else {
                connection.cancel()
                return
            }
            guard error == nil else {
                self.endStream(connection)
                return
            }
            self.lock.lock()
            self.sentCount += 1
            self.sendTimes.append(now)
            if self.sendTimes.count > 60 {
                self.sendTimes.removeFirst(self.sendTimes.count - 60)
            }
            self.lock.unlock()
            self.sendHands(on: connection, stream: next)
        })
    }

    private func endStream(_ connection: NWConnection) {
        lock.lock()
        streams -= 1
        lock.unlock()
        connection.cancel()
    }

    private func respond(_ connection: NWConnection, status: String = "200 OK", text: String) {
        respond(connection, status: status, contentType: "text/plain; charset=utf-8", body: Data(text.utf8))
    }

    private func respondJSON(_ connection: NWConnection, _ object: [String: Any]) {
        guard JSONSerialization.isValidJSONObject(object),
              let body = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else {
            respond(connection, status: "500 Internal Server Error", text: "json encode failed\n")
            return
        }
        respond(connection, contentType: "application/json", body: body)
    }

    private func respond(_ connection: NWConnection, status: String = "200 OK", contentType: String, body: Data) {
        var header = "HTTP/1.1 \(status)\r\nContent-Type: \(contentType)\r\nContent-Length: \(body.count)\r\n"
        header += "Cache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
        var payload = Data(header.utf8)
        payload.append(body)
        connection.send(content: payload, completion: .contentProcessed { _ in
            connection.cancel()
        })
    }
}
