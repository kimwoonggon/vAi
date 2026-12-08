// vai-camera - the desktop app's webcam on macOS (AVFoundation), as a helper process.
//
// The app (DesktopCamera.kt) starts it and reads framed messages from its stdout:
//   1 byte kind, 4 bytes big-endian length, then the payload
//     'S'  status, UTF-8: "ready <w>x<h>", "denied", "restricted", "nodevice", "error <text>"
//     'F'  a preview frame, JPEG (about 15 per second, at most 960 px wide)
//     'P'  a photo was saved: its path, UTF-8 ("error <text>" when it was not)
// and writes commands to its stdin, one per line:
//   shot <path>   save the newest full-size frame there as a JPEG
//   quit
// Nothing is written anywhere else: the photo goes only to the path the app names.
// Camera permission: macOS asks on first use (for the app that launched the process);
// a refusal is reported as "denied" and the helper exits.

import AVFoundation
import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers

let out = FileHandle.standardOutput
let outLock = NSLock()

func send(_ kind: UInt8, _ payload: Data) {
    var header = Data([kind])
    var n = UInt32(payload.count).bigEndian
    header.append(Data(bytes: &n, count: 4))
    outLock.lock()
    out.write(header + payload)
    outLock.unlock()
}

func status(_ text: String) { send(UInt8(ascii: "S"), Data(text.utf8)) }

func jpeg(_ image: CGImage, quality: Double) -> Data? {
    let data = NSMutableData()
    guard let dest = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
    CGImageDestinationAddImage(dest, image, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
    return CGImageDestinationFinalize(dest) ? data as Data : nil
}

final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    let queue = DispatchQueue(label: "vai-camera")
    let context = CIContext()
    var latest: CIImage?
    var lastPreview = Date.distantPast
    let latestLock = NSLock()

    func start() -> Bool {
        guard let device = AVCaptureDevice.default(for: .video) else { status("nodevice"); return false }
        do {
            let input = try AVCaptureDeviceInput(device: device)
            session.beginConfiguration()
            session.sessionPreset = session.canSetSessionPreset(.hd1920x1080) ? .hd1920x1080 : .high
            guard session.canAddInput(input) else { status("error cannot use the camera"); return false }
            session.addInput(input)
            let output = AVCaptureVideoDataOutput()
            output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            output.alwaysDiscardsLateVideoFrames = true
            output.setSampleBufferDelegate(self, queue: queue)
            guard session.canAddOutput(output) else { status("error cannot read the camera"); return false }
            session.addOutput(output)
            session.commitConfiguration()
            session.startRunning()
            let d = device.activeFormat.formatDescription.dimensions
            status("ready \(d.width)x\(d.height)")
            return true
        } catch {
            status("error \(error.localizedDescription)")
            return false
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let image = CIImage(cvPixelBuffer: buffer)
        latestLock.lock(); latest = image; latestLock.unlock()
        let now = Date()
        if now.timeIntervalSince(lastPreview) < 1.0 / 15.0 { return }
        lastPreview = now
        let scale = min(1.0, 960.0 / image.extent.width)
        let small = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        if let cg = context.createCGImage(small, from: small.extent), let data = jpeg(cg, quality: 0.7) {
            send(UInt8(ascii: "F"), data)
        }
    }

    func shot(_ path: String) {
        queue.async {
            self.latestLock.lock(); let image = self.latest; self.latestLock.unlock()
            guard let image, let cg = self.context.createCGImage(image, from: image.extent), let data = jpeg(cg, quality: 0.92) else {
                send(UInt8(ascii: "P"), Data("error no frame yet".utf8)); return
            }
            do {
                try data.write(to: URL(fileURLWithPath: path))
                send(UInt8(ascii: "P"), Data(path.utf8))
            } catch {
                send(UInt8(ascii: "P"), Data("error \(error.localizedDescription)".utf8))
            }
        }
    }
}

func authorized() -> Bool {
    switch AVCaptureDevice.authorizationStatus(for: .video) {
    case .authorized: return true
    case .denied: status("denied"); return false
    case .restricted: status("restricted"); return false
    case .notDetermined:
        let done = DispatchSemaphore(value: 0)
        var granted = false
        AVCaptureDevice.requestAccess(for: .video) { ok in granted = ok; done.signal() }
        done.wait()
        if !granted { status("denied") }
        return granted
    @unknown default: status("denied"); return false
    }
}

if CommandLine.arguments.contains("--status") {
    // Only says whether the camera may be used (no prompt, no capture).
    let s = AVCaptureDevice.authorizationStatus(for: .video)
    print(s == .authorized ? "authorized" : s == .denied ? "denied" : s == .restricted ? "restricted" : "notDetermined")
    exit(0)
}

guard authorized() else { exit(2) }
let camera = Camera()
guard camera.start() else { exit(3) }

Thread.detachNewThread {
    while let line = readLine() {
        if line == "quit" { break }
        if line.hasPrefix("shot ") { camera.shot(String(line.dropFirst(5))) }
    }
    camera.session.stopRunning()
    exit(0)
}
RunLoop.main.run()
