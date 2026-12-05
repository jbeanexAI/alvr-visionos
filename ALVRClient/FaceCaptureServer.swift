//
//  FaceCaptureServer.swift
//
//  Debug HTTP server for tuning Persona face tracking. Serves the exact camera frame that the
//  Vision landmark pass analyzed, together with its landmarks and the values derived from it.
//
//  GET  /              endpoint list
//  GET  /status        server and analysis rate
//  GET  /state.json    latest analysis (landmarks, blendshapes, fb70, metrics, calibration)
//  GET  /frame.jpg     latest analyzed frame (?quality=0.92&maxw=1920), also /frame.png
//  GET  /capture       frame + state from the same analysis as JSON (?format=jpg|png&quality=&maxw=)
//  GET  /stream.mjpg   live MJPEG stream of each newly analyzed frame (?fps=30&maxw=640&quality=0.8); parts carry
//                      X-Frame-Index and X-Unix-Time (capture time) headers
//  POST /recalibrate   resets the neutral-face calibration so it is resampled
//

import Foundation
import Network
import CoreImage
import CoreVideo
import ImageIO
import QuartzCore
import Vision

final class FaceCaptureServer {
    static let shared = FaceCaptureServer()
    static let port: UInt16 = 9960
    static let bonjourType = "_alvrface._tcp"

    private struct Snapshot {
        let frameIndex: Int
        let publishedAt: CFTimeInterval
        let pixelBuffer: CVPixelBuffer
        let state: [String: Any]
    }

    /// Called on the main queue when a client requests recalibration.
    var onRecalibrate: (() -> Void)?

    private let queue = DispatchQueue(label: "alvr.face.capture.server")
    private let lock = NSLock()
    private var listener: NWListener?
    private var latest: Snapshot?
    private var publishedCount = 0
    private var publishTimes: [CFTimeInterval] = []
    private let startTime = CACurrentMediaTime()
    private let ciContext = CIContext(options: [.cacheIntermediates: false])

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
            newListener.service = NWListener.Service(name: "ALVR Face Capture", type: Self.bonjourType)
            newListener.newConnectionHandler = { [weak self] connection in
                self?.accept(connection)
            }
            newListener.stateUpdateHandler = { [weak self] state in
                print("FaceCaptureServer:", state)
                if case .failed = state {
                    self?.stop()
                }
            }
            newListener.start(queue: queue)
            listener = newListener
        } catch {
            print("FaceCaptureServer failed to start:", error)
        }
    }

    func stop() {
        lock.lock()
        let oldListener = listener
        listener = nil
        latest = nil
        lock.unlock()
        oldListener?.cancel()
    }

    /// `state` must contain only JSON-compatible values; non-finite numbers are replaced with null.
    func publish(pixelBuffer: CVPixelBuffer, frameIndex: Int, state: [String: Any]) {
        let now = CACurrentMediaTime()
        lock.lock()
        defer { lock.unlock() }
        guard listener != nil else { return }

        latest = Snapshot(frameIndex: frameIndex, publishedAt: now, pixelBuffer: pixelBuffer, state: state)
        publishedCount += 1
        publishTimes.append(now)
        if publishTimes.count > 60 {
            publishTimes.removeFirst(publishTimes.count - 60)
        }
    }

    // MARK: - Face description

    static func describe(_ face: VNFaceObservation) -> [String: Any] {
        let box = face.boundingBox
        var description: [String: Any] = [
            "bbox": [Double(box.minX), Double(box.minY), Double(box.width), Double(box.height)],
            "confidence": Double(face.confidence),
        ]
        if let roll = face.roll {
            description["roll"] = roll.doubleValue
        }
        if let yaw = face.yaw {
            description["yaw"] = yaw.doubleValue
        }
        if let pitch = face.pitch {
            description["pitch"] = pitch.doubleValue
        }

        guard let landmarks = face.landmarks else {
            return description
        }
        description["landmarks_confidence"] = Double(landmarks.confidence)

        let regions: [(String, VNFaceLandmarkRegion2D?)] = [
            ("allPoints", landmarks.allPoints),
            ("faceContour", landmarks.faceContour),
            ("leftEye", landmarks.leftEye),
            ("rightEye", landmarks.rightEye),
            ("leftEyebrow", landmarks.leftEyebrow),
            ("rightEyebrow", landmarks.rightEyebrow),
            ("nose", landmarks.nose),
            ("noseCrest", landmarks.noseCrest),
            ("medianLine", landmarks.medianLine),
            ("outerLips", landmarks.outerLips),
            ("innerLips", landmarks.innerLips),
            ("leftPupil", landmarks.leftPupil),
            ("rightPupil", landmarks.rightPupil),
        ]
        var regionDescriptions: [String: Any] = [:]
        for (name, region) in regions {
            guard let region else { continue }
            var regionDescription: [String: Any] = [
                "normalized": region.normalizedPoints.map { [Double($0.x), Double($0.y)] },
            ]
            if let precision = region.precisionEstimatesPerPoint {
                regionDescription["precision"] = precision.map { Double($0) }
            }
            regionDescriptions[name] = regionDescription
        }
        description["landmarks"] = regionDescriptions
        return description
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
        let method = String(parts[0])
        var query: [String: String] = [:]
        for item in components.queryItems ?? [] {
            query[item.name] = item.value ?? ""
        }
        let quality = min(max(Double(query["quality"] ?? "") ?? 0.92, 0.1), 1.0)
        let maxWidth = query["maxw"].flatMap { Int($0) }

        switch (method, components.path) {
        case ("GET", "/"):
            respond(connection, text: """
                ALVR face capture server
                GET  /status
                GET  /state.json
                GET  /frame.jpg   (?quality=0.92&maxw=1920)
                GET  /frame.png
                GET  /capture     (?format=jpg|png&quality=0.92&maxw=1920)
                GET  /stream.mjpg (?fps=30&maxw=640&quality=0.8)
                POST /recalibrate

                """)
        case ("GET", "/status"):
            respondJSON(connection, status())
        case ("GET", "/state.json"):
            guard let snapshot = currentSnapshot() else {
                respondNoSnapshot(connection)
                return
            }
            respondJSON(connection, stateWithAge(snapshot))
        case ("GET", "/frame.jpg"), ("GET", "/frame.png"):
            guard let snapshot = currentSnapshot() else {
                respondNoSnapshot(connection)
                return
            }
            let format = components.path.hasSuffix(".png") ? "png" : "jpg"
            guard let image = encode(snapshot.pixelBuffer, format: format, quality: quality, maxWidth: maxWidth) else {
                respond(connection, status: "500 Internal Server Error", text: "encode failed\n")
                return
            }
            respond(connection, contentType: format == "png" ? "image/png" : "image/jpeg", body: image,
                    extraHeaders: ["X-Frame-Index": String(snapshot.frameIndex)])
        case ("GET", "/capture"):
            guard let snapshot = currentSnapshot() else {
                respondNoSnapshot(connection)
                return
            }
            let format = query["format"] == "png" ? "png" : "jpg"
            guard let image = encode(snapshot.pixelBuffer, format: format, quality: quality, maxWidth: maxWidth) else {
                respond(connection, status: "500 Internal Server Error", text: "encode failed\n")
                return
            }
            respondJSON(connection, [
                "state": stateWithAge(snapshot),
                "image": [
                    "format": format,
                    "source_width": CVPixelBufferGetWidth(snapshot.pixelBuffer),
                    "source_height": CVPixelBufferGetHeight(snapshot.pixelBuffer),
                    "base64": image.base64EncodedString(),
                ] as [String: Any],
            ])
        case ("GET", "/stream.mjpg"):
            let fps = min(max(Double(query["fps"] ?? "") ?? 30.0, 1.0), 60.0)
            let streamQuality = min(max(Double(query["quality"] ?? "") ?? 0.8, 0.1), 1.0)
            streamMJPEG(on: connection, minInterval: 1.0 / fps, maxWidth: maxWidth ?? 640, quality: streamQuality)
        case ("GET", "/recalibrate"), ("POST", "/recalibrate"):
            DispatchQueue.main.async { [weak self] in
                self?.onRecalibrate?()
            }
            respond(connection, text: "recalibration requested\n")
        default:
            respond(connection, status: "404 Not Found", text: "not found\n")
        }
    }

    private func currentSnapshot() -> Snapshot? {
        lock.lock()
        defer { lock.unlock() }
        return latest
    }

    private func stateWithAge(_ snapshot: Snapshot) -> [String: Any] {
        var state = snapshot.state
        state["age_s"] = CACurrentMediaTime() - snapshot.publishedAt
        return state
    }

    private func status() -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        let now = CACurrentMediaTime()
        var analysisFps = 0.0
        if publishTimes.count >= 2, let first = publishTimes.first, let last = publishTimes.last, last > first {
            analysisFps = Double(publishTimes.count - 1) / (last - first)
        }
        let info = Bundle.main.infoDictionary ?? [:]
        var result: [String: Any] = [
            "port": Int(Self.port),
            "uptime_s": now - startTime,
            "snapshots_published": publishedCount,
            "analysis_fps": analysisFps,
            "app_version": "\(info["CFBundleShortVersionString"] ?? "?") (\(info["CFBundleVersion"] ?? "?"))",
            "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
        ]
        if let latest {
            result["latest_age_s"] = now - latest.publishedAt
            result["latest_frame_index"] = latest.frameIndex
        }
        return result
    }

    private func encode(_ pixelBuffer: CVPixelBuffer, format: String, quality: Double, maxWidth: Int?) -> Data? {
        var image = CIImage(cvPixelBuffer: pixelBuffer)
        if let maxWidth, maxWidth > 0, image.extent.width > CGFloat(maxWidth) {
            let scale = CGFloat(maxWidth) / image.extent.width
            image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        if format == "png" {
            return ciContext.pngRepresentation(of: image, format: .RGBA8, colorSpace: colorSpace, options: [:])
        }
        let qualityKey = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        return ciContext.jpegRepresentation(of: image, colorSpace: colorSpace, options: [qualityKey: quality])
    }

    private struct StreamState {
        let boundary = "alvrfaceframe"
        let minInterval: Double
        let maxWidth: Int
        let quality: Double
        var lastFrameIndex = -1
        var lastSentAt: CFTimeInterval = 0
    }

    private func streamMJPEG(on connection: NWConnection, minInterval: Double, maxWidth: Int, quality: Double) {
        let stream = StreamState(minInterval: minInterval, maxWidth: maxWidth, quality: quality)
        let header = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=\(stream.boundary)\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
        connection.send(content: Data(header.utf8), completion: .contentProcessed { [weak self] error in
            guard error == nil else {
                connection.cancel()
                return
            }
            self?.sendMJPEGFrame(on: connection, stream: stream)
        })
    }

    /// Sends each newly published frame as soon as it exists, at most once per `minInterval`. Frames published while a
    /// send is in flight are skipped, so a slow client never builds up a backlog.
    private func sendMJPEGFrame(on connection: NWConnection, stream: StreamState) {
        guard isRunning else {
            connection.cancel()
            return
        }
        let now = CACurrentMediaTime()
        // 0.8 lets frames that arrive slightly early through, so capture jitter doesn't drop frames at the fps cap.
        guard let snapshot = currentSnapshot(), snapshot.frameIndex != stream.lastFrameIndex,
              now - stream.lastSentAt >= stream.minInterval * 0.8,
              let jpeg = encode(snapshot.pixelBuffer, format: "jpg", quality: stream.quality, maxWidth: stream.maxWidth) else {
            queue.asyncAfter(deadline: .now() + 0.005) { [weak self] in
                self?.sendMJPEGFrame(on: connection, stream: stream)
            }
            return
        }
        var partHeader = "--\(stream.boundary)\r\nContent-Type: image/jpeg\r\nContent-Length: \(jpeg.count)\r\n"
        partHeader += "X-Frame-Index: \(snapshot.frameIndex)\r\n"
        if let captureTime = snapshot.state["unix_time"] as? Double {
            partHeader += "X-Unix-Time: \(String(format: "%.6f", captureTime))\r\n"
        }
        partHeader += "\r\n"
        var part = Data(partHeader.utf8)
        part.append(jpeg)
        part.append(Data("\r\n".utf8))

        var next = stream
        next.lastFrameIndex = snapshot.frameIndex
        next.lastSentAt = now
        connection.send(content: part, completion: .contentProcessed { [weak self] error in
            guard error == nil else {
                connection.cancel()
                return
            }
            self?.sendMJPEGFrame(on: connection, stream: next)
        })
    }

    private func respondNoSnapshot(_ connection: NWConnection) {
        respond(connection, status: "503 Service Unavailable",
                text: "no analyzed frame yet; Persona face tracking must be on with the RealityKit renderer\n")
    }

    private func respond(_ connection: NWConnection, status: String = "200 OK", text: String) {
        respond(connection, status: status, contentType: "text/plain; charset=utf-8", body: Data(text.utf8))
    }

    private func respondJSON(_ connection: NWConnection, _ object: [String: Any]) {
        let sanitized = Self.sanitize(object)
        guard JSONSerialization.isValidJSONObject(sanitized),
              let body = try? JSONSerialization.data(withJSONObject: sanitized, options: [.sortedKeys]) else {
            respond(connection, status: "500 Internal Server Error", text: "json encode failed\n")
            return
        }
        respond(connection, contentType: "application/json", body: body)
    }

    private func respond(_ connection: NWConnection, status: String = "200 OK", contentType: String, body: Data,
                         extraHeaders: [String: String] = [:]) {
        var header = "HTTP/1.1 \(status)\r\nContent-Type: \(contentType)\r\nContent-Length: \(body.count)\r\n"
        header += "Cache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n"
        for (name, value) in extraHeaders {
            header += "\(name): \(value)\r\n"
        }
        header += "\r\n"
        var payload = Data(header.utf8)
        payload.append(body)
        connection.send(content: payload, completion: .contentProcessed { _ in
            connection.cancel()
        })
    }

    /// JSONSerialization raises an Objective-C exception on NaN or infinity, which would crash the app.
    private static func sanitize(_ value: Any) -> Any {
        switch value {
        case let bool as Bool:
            return bool
        case let int as Int:
            return int
        case let double as Double:
            return double.isFinite ? double : NSNull()
        case let float as Float:
            return float.isFinite ? Double(float) : NSNull()
        case let cgFloat as CGFloat:
            return cgFloat.isFinite ? Double(cgFloat) : NSNull()
        case let string as String:
            return string
        case let array as [Any]:
            return array.map { sanitize($0) }
        case let dictionary as [String: Any]:
            return dictionary.mapValues { sanitize($0) }
        case is NSNull:
            return value
        default:
            return String(describing: value)
        }
    }
}
