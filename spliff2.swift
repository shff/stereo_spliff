// spliff2.swift — same pipeline as spliff.swift but does STFT/iSTFT in vDSP
// and runs the spectrogram-only CoreML model on the Neural Engine.
//
// Build: swiftc -O spliff2.swift -o spliff2
// Usage: ./spliff2 <input.wav> [output_dir]

import Foundation
import AVFoundation
import CoreML
import Accelerate

// MARK: - Constants (must match model_spec_traceable.py / inference)

let SAMPLE_RATE: Double = 44100
let CHUNK_SIZE = 130560
let N_FFT = 2048
let HOP_LENGTH = 512
let DIM_F = 1024
let N_BINS = N_FFT / 2 + 1                 // 1025
let N_FRAMES = 256                          // (CHUNK_SIZE + 2 * (N_FFT/2) - N_FFT) / HOP + 1 = 256
let SPEC_CHANNELS = 4                       // audio_c (2) * 2 (real,imag)
let NUM_OVERLAP = 1
let STEP = CHUNK_SIZE / NUM_OVERLAP
let BORDER = CHUNK_SIZE - STEP
let FADE_SIZE = CHUNK_SIZE / 10

enum SpliffError: Error, CustomStringConvertible {
    case usage, fileNotFound(String), modelNotFound(String)
    case audioOpen(String), audioRead(String), audioWrite(String)
    case predictionFailed(String), dspSetup(String)

    var description: String {
        switch self {
        case .usage: return "usage: spliff2 <input.wav> [output_dir]"
        case .fileNotFound(let s): return "file not found: \(s)"
        case .modelNotFound(let s): return "model_spec.mlpackage not found near binary: \(s)"
        case .audioOpen(let s): return "could not open audio: \(s)"
        case .audioRead(let s): return "could not read audio: \(s)"
        case .audioWrite(let s): return "could not write audio: \(s)"
        case .predictionFailed(let s): return "CoreML predict failed: \(s)"
        case .dspSetup(let s): return "vDSP setup failed: \(s)"
        }
    }
}

// MARK: - WAV I/O via AVFoundation (same as spliff.swift)

func loadAudioStereo44k(url: URL) throws -> [[Float]] {
    let file = try AVAudioFile(forReading: url)
    let srcFormat = file.processingFormat

    guard let dstFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: SAMPLE_RATE, channels: 2, interleaved: false
    ) else { throw SpliffError.audioOpen("dst format") }

    guard let converter = AVAudioConverter(from: srcFormat, to: dstFormat) else {
        throw SpliffError.audioOpen("converter alloc")
    }

    let srcCap: AVAudioFrameCount = 8192
    guard let srcBuf = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: srcCap) else {
        throw SpliffError.audioOpen("src buf")
    }
    let ratio = dstFormat.sampleRate / srcFormat.sampleRate
    let dstCap = AVAudioFrameCount(Double(srcCap) * ratio + 1024)
    guard let dstBuf = AVAudioPCMBuffer(pcmFormat: dstFormat, frameCapacity: dstCap) else {
        throw SpliffError.audioOpen("dst buf")
    }

    var left: [Float] = [], right: [Float] = []
    let estimate = Int(Double(file.length) * ratio + 1024)
    left.reserveCapacity(estimate); right.reserveCapacity(estimate)

    var done = false
    while !done {
        let status = converter.convert(to: dstBuf, error: nil) { _, outStatus in
            do {
                if file.framePosition >= file.length {
                    outStatus.pointee = .endOfStream; return nil
                }
                try file.read(into: srcBuf)
                if srcBuf.frameLength == 0 { outStatus.pointee = .endOfStream; return nil }
                outStatus.pointee = .haveData; return srcBuf
            } catch {
                outStatus.pointee = .endOfStream; return nil
            }
        }
        let frames = Int(dstBuf.frameLength)
        if frames > 0, let chans = dstBuf.floatChannelData {
            left.append(contentsOf: UnsafeBufferPointer(start: chans[0], count: frames))
            right.append(contentsOf: UnsafeBufferPointer(start: chans[1], count: frames))
        }
        switch status {
        case .haveData: continue
        case .inputRanDry, .endOfStream: done = true
        case .error: throw SpliffError.audioRead("converter error")
        @unknown default: done = true
        }
    }
    return [left, right]
}

func writeWavStereo44k(url: URL, audio: [[Float]]) throws {
    let frames = audio[0].count
    guard let format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: SAMPLE_RATE, channels: 2, interleaved: false
    ) else { throw SpliffError.audioWrite("format") }
    let file = try AVAudioFile(forWriting: url, settings: format.settings,
                                commonFormat: .pcmFormatFloat32, interleaved: false)
    let chunk = 32768
    var pos = 0
    while pos < frames {
        let n = min(chunk, frames - pos)
        guard let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)) else {
            throw SpliffError.audioWrite("buf")
        }
        buf.frameLength = AVAudioFrameCount(n)
        let chans = buf.floatChannelData!
        audio[0].withUnsafeBufferPointer { src in
            chans[0].update(from: src.baseAddress!.advanced(by: pos), count: n)
        }
        audio[1].withUnsafeBufferPointer { src in
            chans[1].update(from: src.baseAddress!.advanced(by: pos), count: n)
        }
        try file.write(from: buf)
        pos += n
    }
}

// MARK: - vDSP STFT / iSTFT

/// Holds vDSP FFT setup + precomputed Hann window. Reusable across chunks.
final class STFTProcessor {
    let nFFT: Int
    let hop: Int
    let nBins: Int
    let nFrames: Int
    let chunkSize: Int
    let log2n: vDSP_Length
    let setup: FFTSetup
    let window: [Float]
    let windowSq: [Float]
    // Output length of iSTFT before stripping center-padding: nFrames * hop + (nFFT - hop)
    // = nFrames * hop + nFFT - hop. With nFrames = 256, hop = 512, nFFT = 2048:
    // 256*512 + 2048 - 512 = 131072 + 1536 = 132608. After stripping nFFT/2 each side = 130560.
    let istftRawLen: Int

    init(nFFT: Int, hop: Int, nFrames: Int, chunkSize: Int) throws {
        self.nFFT = nFFT
        self.hop = hop
        self.nBins = nFFT / 2 + 1
        self.nFrames = nFrames
        self.chunkSize = chunkSize
        self.log2n = vDSP_Length(log2(Double(nFFT)))
        guard let setup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else {
            throw SpliffError.dspSetup("vDSP_create_fftsetup")
        }
        self.setup = setup
        // Hann window, periodic (matches torch.hann_window(periodic=True))
        var w = [Float](repeating: 0, count: nFFT)
        for i in 0..<nFFT {
            w[i] = 0.5 * (1.0 - Float(cos(2.0 * Double.pi * Double(i) / Double(nFFT))))
        }
        self.window = w
        self.windowSq = w.map { $0 * $0 }
        self.istftRawLen = nFrames * hop + nFFT - hop
    }

    deinit {
        vDSP_destroy_fftsetup(setup)
    }

    /// Compute STFT of one channel. Input length must be `chunkSize`.
    /// Output: (nBins * 2 * nFrames) — `real[bin][frame]` first, then `imag[bin][frame]`.
    /// Layout chosen for easy slicing into model input.
    func stft(_ x: [Float], realOut: UnsafeMutablePointer<Float>, imagOut: UnsafeMutablePointer<Float>) {
        // Reflect-pad with N/2 on each side (matches center=True)
        let pad = nFFT / 2
        let paddedLen = chunkSize + 2 * pad
        var padded = [Float](repeating: 0, count: paddedLen)
        x.withUnsafeBufferPointer { src in
            // Left reflect: x[pad], x[pad-1], ..., x[1]
            for i in 0..<pad { padded[i] = src[pad - i] }
            // Body
            padded.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress!.advanced(by: pad).update(from: src.baseAddress!, count: chunkSize)
            }
            // Right reflect: x[n-2], x[n-3], ..., x[n-pad-1]
            for i in 0..<pad { padded[pad + chunkSize + i] = src[chunkSize - 2 - i] }
        }

        // Frame buffers (windowed input + FFT split-complex output)
        var framed = [Float](repeating: 0, count: nFFT)
        // vDSP packed split-complex: nFFT/2 complex values (DC + nFFT/2-1 bins + Nyquist packed in imag[0])
        let halfN = nFFT / 2
        var fftReal = [Float](repeating: 0, count: halfN)
        var fftImag = [Float](repeating: 0, count: halfN)

        for f in 0..<nFrames {
            let start = f * hop
            // window x[start ..< start+nFFT]
            padded.withUnsafeBufferPointer { src in
                vDSP_vmul(src.baseAddress!.advanced(by: start), 1,
                          window, 1,
                          &framed, 1,
                          vDSP_Length(nFFT))
            }

            // Convert real to split-complex (interleaved → split)
            framed.withUnsafeBytes { rawPtr in
                let cplx = rawPtr.baseAddress!.assumingMemoryBound(to: DSPComplex.self)
                fftReal.withUnsafeMutableBufferPointer { rp in
                    fftImag.withUnsafeMutableBufferPointer { ip in
                        var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                        vDSP_ctoz(cplx, 2, &split, 1, vDSP_Length(halfN))
                    }
                }
            }

            // Forward FFT
            fftReal.withUnsafeMutableBufferPointer { rp in
                fftImag.withUnsafeMutableBufferPointer { ip in
                    var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                    vDSP_fft_zrip(setup, &split, 1, log2n, FFTDirection(FFT_FORWARD))
                }
            }

            // vDSP packs Nyquist into fftImag[0]. Unpack:
            //   bin 0 (DC)     -> real = fftReal[0] / 2, imag = 0
            //   bin k (1..N/2-1) -> real = fftReal[k] / 2, imag = fftImag[k] / 2
            //   bin N/2 (Nyq)  -> real = fftImag[0] / 2, imag = 0
            // The /2 scaling is because vDSP's real FFT doubles all bins.
            // We then apply our STFT sign convention: torch.stft uses e^{-i 2π k n / N},
            // so imag should be -sin. vDSP's real FFT uses the same convention, so imag
            // already has the right sign. No extra negation needed — confirmed by the
            // basis we derived in model_traceable.py.

            let scale: Float = 0.5
            // DC
            realOut[0 * nFrames + f] = fftReal[0] * scale
            imagOut[0 * nFrames + f] = 0
            for k in 1..<halfN {
                realOut[k * nFrames + f] = fftReal[k] * scale
                imagOut[k * nFrames + f] = fftImag[k] * scale
            }
            // Nyquist
            realOut[halfN * nFrames + f] = fftImag[0] * scale
            imagOut[halfN * nFrames + f] = 0
        }
    }

    /// Inverse STFT for one channel.
    /// Input: realIn / imagIn of shape (nBins, nFrames) flat row-major.
    /// Output: chunkSize-length time-domain signal (overlap-add + window^2 normalization
    /// + strip nFFT/2 center padding on each side).
    func istft(realIn: UnsafePointer<Float>, imagIn: UnsafePointer<Float>, out: UnsafeMutablePointer<Float>) {
        let halfN = nFFT / 2
        var ola = [Float](repeating: 0, count: istftRawLen)
        var norm = [Float](repeating: 0, count: istftRawLen)

        var fftReal = [Float](repeating: 0, count: halfN)
        var fftImag = [Float](repeating: 0, count: halfN)
        var frameOut = [Float](repeating: 0, count: nFFT)

        for f in 0..<nFrames {
            // Pack bins back to vDSP split-complex format
            // bin 0 (DC): fftReal[0] = realIn[0,f] * 2
            // bin k (1..halfN-1): fftReal[k] = realIn[k,f] * 2, fftImag[k] = imagIn[k,f] * 2
            // bin halfN (Nyquist): fftImag[0] = realIn[halfN,f] * 2
            fftReal[0] = realIn[0 * nFrames + f] * 2
            fftImag[0] = realIn[halfN * nFrames + f] * 2
            for k in 1..<halfN {
                fftReal[k] = realIn[k * nFrames + f] * 2
                fftImag[k] = imagIn[k * nFrames + f] * 2
            }

            // Inverse FFT (in-place split-complex)
            fftReal.withUnsafeMutableBufferPointer { rp in
                fftImag.withUnsafeMutableBufferPointer { ip in
                    var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                    vDSP_fft_zrip(setup, &split, 1, log2n, FFTDirection(FFT_INVERSE))
                }
            }

            // Convert split-complex back to interleaved real array.
            // Inverse FFT result is in split form; we need real samples.
            // vDSP_ztoc gives interleaved complex; for IFFT real output, we use vDSP_ztoc
            // and take the resulting interleaved real parts. But actually for real iFFT,
            // we should use vDSP_fft_zrip in INVERSE + then ztoc to get nFFT real samples.
            fftReal.withUnsafeBufferPointer { rp in
                fftImag.withUnsafeBufferPointer { ip in
                    var split = DSPSplitComplex(
                        realp: UnsafeMutablePointer(mutating: rp.baseAddress!),
                        imagp: UnsafeMutablePointer(mutating: ip.baseAddress!)
                    )
                    frameOut.withUnsafeMutableBytes { rawPtr in
                        let cplx = rawPtr.baseAddress!.assumingMemoryBound(to: DSPComplex.self)
                        vDSP_ztoc(&split, 1, cplx, 2, vDSP_Length(halfN))
                    }
                }
            }

            // vDSP_fft_zrip forward+inverse round-trips to 2*N*x[n] (factor 2 from
            // forward's bin-doubling + factor N from inverse's sum form). We undid the
            // doubling on the forward side (the *0.5 scale in stft), so re-double here
            // (the *2 bin packing above) and divide by 2N total to recover x[n].
            var scale: Float = 1.0 / (2.0 * Float(nFFT))
            vDSP_vsmul(frameOut, 1, &scale, &frameOut, 1, vDSP_Length(nFFT))

            // Window the frame, then overlap-add and accumulate window^2 envelope.
            // We apply window during synthesis (matches torch.istft with window).
            let start = f * hop
            frameOut.withUnsafeMutableBufferPointer { fop in
                vDSP_vmul(fop.baseAddress!, 1, window, 1, fop.baseAddress!, 1, vDSP_Length(nFFT))
                ola.withUnsafeMutableBufferPointer { op in
                    vDSP_vadd(op.baseAddress!.advanced(by: start), 1,
                              fop.baseAddress!, 1,
                              op.baseAddress!.advanced(by: start), 1,
                              vDSP_Length(nFFT))
                }
            }
            norm.withUnsafeMutableBufferPointer { np in
                vDSP_vadd(np.baseAddress!.advanced(by: start), 1,
                          windowSq, 1,
                          np.baseAddress!.advanced(by: start), 1,
                          vDSP_Length(nFFT))
            }
        }

        // Normalize by window-squared envelope (avoid divide-by-zero at edges)
        for i in 0..<istftRawLen {
            let n = norm[i]
            ola[i] = n > 1e-11 ? ola[i] / n : 0
        }

        // Strip center padding (nFFT/2 each side)
        let pad = nFFT / 2
        ola.withUnsafeBufferPointer { src in
            out.update(from: src.baseAddress!.advanced(by: pad), count: chunkSize)
        }
    }
}

// MARK: - Reflect pad helper (whole-audio)

func reflectPad(_ a: [Float], pad: Int) -> [Float] {
    let n = a.count
    precondition(pad < n)
    var out = [Float](repeating: 0, count: n + 2 * pad)
    for i in 0..<pad { out[i] = a[pad - i] }
    out.withUnsafeMutableBufferPointer { dst in
        a.withUnsafeBufferPointer { src in
            dst.baseAddress!.advanced(by: pad).update(from: src.baseAddress!, count: n)
        }
    }
    for i in 0..<pad { out[pad + n + i] = a[n - 2 - i] }
    return out
}

enum WindowKind { case first, normal, last }
func makeOLAWindow(kind: WindowKind) -> [Float] {
    var w = [Float](repeating: 1, count: CHUNK_SIZE)
    let f = FADE_SIZE
    for i in 0..<f { w[i] = Float(i) / Float(f - 1) }
    for i in 0..<f { w[CHUNK_SIZE - f + i] = 1.0 - Float(i) / Float(f - 1) }
    switch kind {
    case .normal: break
    case .first: for i in 0..<f { w[i] = 1 }
    case .last:  for i in 0..<f { w[CHUNK_SIZE - f + i] = 1 }
    }
    return w
}

// MARK: - CoreML wrapper for spec-only model

final class SpecSeparator {
    let model: MLModel
    let inArr: MLMultiArray
    let log2n = vDSP_Length(log2(Double(N_FFT)))

    init(url: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        let compiled: URL = url.pathExtension == "mlmodelc" ? url : try MLModel.compileModel(at: url)
        self.model = try MLModel(contentsOf: compiled, configuration: cfg)
        self.inArr = try MLMultiArray(shape: [1, NSNumber(value: SPEC_CHANNELS),
                                              NSNumber(value: DIM_F), NSNumber(value: N_FRAMES)],
                                       dataType: .float32)
    }

    /// spec shape: (SPEC_CHANNELS, DIM_F, N_FRAMES) flat in chan-major row-major order.
    func predict(spec: UnsafePointer<Float>, count: Int) throws -> MLMultiArray {
        let dst = inArr.dataPointer.bindMemory(to: Float.self, capacity: count)
        dst.update(from: spec, count: count)
        let provider = try MLDictionaryFeatureProvider(dictionary: ["spec": MLFeatureValue(multiArray: inArr)])
        let out = try model.prediction(from: provider)
        guard let outArr = out.featureValue(for: "output")?.multiArrayValue else {
            throw SpliffError.predictionFailed("no output")
        }
        return outArr
    }
}

// MARK: - Per-chunk pipeline: STFT (vDSP) -> CoreML -> iSTFT (vDSP)

func processChunk(chunkL: [Float], chunkR: [Float],
                  stft: STFTProcessor, sep: SpecSeparator,
                  outL: UnsafeMutablePointer<Float>, outR: UnsafeMutablePointer<Float>) throws
{
    // Build (SPEC_CHANNELS, DIM_F, N_FRAMES) spec input.
    // Layout in ConvSTFT was (1, 4, n_bins, frames)[..., :dim_f, :] where 4 = audio_c * 2 packed as
    // stack([real_per_audio_c, imag_per_audio_c], dim=1).reshape(1, 4, ...).
    // Concretely after reshape: channel 0 = L_real, ch 1 = L_imag, ch 2 = R_real, ch 3 = R_imag.
    let perChan = DIM_F * N_FRAMES
    var spec = [Float](repeating: 0, count: SPEC_CHANNELS * perChan)

    // STFT writes (N_BINS, N_FRAMES) into a temp; we copy only first DIM_F bins into spec.
    var tmpReal = [Float](repeating: 0, count: N_BINS * N_FRAMES)
    var tmpImag = [Float](repeating: 0, count: N_BINS * N_FRAMES)

    // Left
    tmpReal.withUnsafeMutableBufferPointer { rp in
        tmpImag.withUnsafeMutableBufferPointer { ip in
            stft.stft(chunkL, realOut: rp.baseAddress!, imagOut: ip.baseAddress!)
        }
    }
    // Copy first DIM_F bins into channel 0 (L_real) and channel 1 (L_imag) of spec
    for k in 0..<DIM_F {
        for f in 0..<N_FRAMES {
            spec[0 * perChan + k * N_FRAMES + f] = tmpReal[k * N_FRAMES + f]
            spec[1 * perChan + k * N_FRAMES + f] = tmpImag[k * N_FRAMES + f]
        }
    }

    // Right
    tmpReal.withUnsafeMutableBufferPointer { rp in
        tmpImag.withUnsafeMutableBufferPointer { ip in
            stft.stft(chunkR, realOut: rp.baseAddress!, imagOut: ip.baseAddress!)
        }
    }
    for k in 0..<DIM_F {
        for f in 0..<N_FRAMES {
            spec[2 * perChan + k * N_FRAMES + f] = tmpReal[k * N_FRAMES + f]
            spec[3 * perChan + k * N_FRAMES + f] = tmpImag[k * N_FRAMES + f]
        }
    }

    // Predict
    let outArr: MLMultiArray = try spec.withUnsafeBufferPointer { sp in
        try sep.predict(spec: sp.baseAddress!, count: spec.count)
    }
    let outPtr = outArr.dataPointer.bindMemory(to: Float.self, capacity: SPEC_CHANNELS * perChan)

    // iSTFT each channel pair (zero-padding bins DIM_F..N_BINS)
    func unpackToIstft(channelReal: Int, channelImag: Int, dest: UnsafeMutablePointer<Float>) {
        var fullReal = [Float](repeating: 0, count: N_BINS * N_FRAMES)
        var fullImag = [Float](repeating: 0, count: N_BINS * N_FRAMES)
        for k in 0..<DIM_F {
            for f in 0..<N_FRAMES {
                fullReal[k * N_FRAMES + f] = outPtr[channelReal * perChan + k * N_FRAMES + f]
                fullImag[k * N_FRAMES + f] = outPtr[channelImag * perChan + k * N_FRAMES + f]
            }
        }
        // bins DIM_F..N_BINS already zero
        fullReal.withUnsafeBufferPointer { rp in
            fullImag.withUnsafeBufferPointer { ip in
                stft.istft(realIn: rp.baseAddress!, imagIn: ip.baseAddress!, out: dest)
            }
        }
    }
    unpackToIstft(channelReal: 0, channelImag: 1, dest: outL)
    unpackToIstft(channelReal: 2, channelImag: 3, dest: outR)
}

// MARK: - Demix (overlap-add)

func demix(separator: SpecSeparator, stft: STFTProcessor, mix mixIn: [[Float]]) throws -> [[Float]] {
    let lengthInit = mixIn[0].count
    let padBorder = (lengthInit > 2 * BORDER) && (BORDER > 0)

    var mix: [[Float]]
    if padBorder {
        mix = [reflectPad(mixIn[0], pad: BORDER), reflectPad(mixIn[1], pad: BORDER)]
    } else {
        mix = mixIn
    }
    let totalLen = mix[0].count

    let wNormal = makeOLAWindow(kind: .normal)
    let wFirst  = makeOLAWindow(kind: .first)
    let wLast   = makeOLAWindow(kind: .last)

    var result = [[Float]](repeating: [Float](repeating: 0, count: totalLen), count: 2)
    var counter = [Float](repeating: 0, count: totalLen)

    var i = 0
    var isFirst = true
    let t0 = Date()

    var chunkL = [Float](repeating: 0, count: CHUNK_SIZE)
    var chunkR = [Float](repeating: 0, count: CHUNK_SIZE)
    var yL = [Float](repeating: 0, count: CHUNK_SIZE)
    var yR = [Float](repeating: 0, count: CHUNK_SIZE)

    while i < totalLen {
        let endX = min(i + CHUNK_SIZE, totalLen)
        let segLen = endX - i

        // Zero/reflect-pad chunk to CHUNK_SIZE
        for k in 0..<CHUNK_SIZE { chunkL[k] = 0; chunkR[k] = 0 }
        mix[0].withUnsafeBufferPointer { src in
            chunkL.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress!.update(from: src.baseAddress!.advanced(by: i), count: segLen)
            }
        }
        mix[1].withUnsafeBufferPointer { src in
            chunkR.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress!.update(from: src.baseAddress!.advanced(by: i), count: segLen)
            }
        }
        if segLen < CHUNK_SIZE && segLen > CHUNK_SIZE / 2 {
            let padN = CHUNK_SIZE - segLen
            for k in 0..<padN {
                let srcIdx = segLen - 2 - k
                if srcIdx >= 0 {
                    chunkL[segLen + k] = chunkL[srcIdx]
                    chunkR[segLen + k] = chunkR[srcIdx]
                }
            }
        }

        try yL.withUnsafeMutableBufferPointer { lp in
            try yR.withUnsafeMutableBufferPointer { rp in
                try processChunk(chunkL: chunkL, chunkR: chunkR,
                                 stft: stft, sep: separator,
                                 outL: lp.baseAddress!, outR: rp.baseAddress!)
            }
        }

        let nextI = i + STEP
        let isLast = nextI >= totalLen
        let win: [Float]
        if isFirst { win = wFirst; isFirst = false }
        else if isLast { win = wLast }
        else { win = wNormal }

        // result[c][i..i+segLen] += y[c] * win[..segLen]
        for k in 0..<segLen {
            let w = win[k]
            result[0][i + k] += yL[k] * w
            result[1][i + k] += yR[k] * w
            counter[i + k] += w
        }

        i = nextI
        let pct = min(Double(i) / Double(totalLen), 1.0)
        let elapsed = -t0.timeIntervalSinceNow
        let eta = pct > 0 ? (elapsed / pct - elapsed) : 0
        let total = pct > 0 ? elapsed / pct : 0
        FileHandle.standardError.write(
            "Progress: \(String(format: "%.1f", pct * 100))% — \(Int(eta))s remaining / \(Int(total))s total\r"
                .data(using: .utf8)!)
    }
    FileHandle.standardError.write("\n".data(using: .utf8)!)

    for c in 0..<2 {
        for k in 0..<totalLen {
            let cnt = counter[k]
            result[c][k] = cnt > 1e-12 ? result[c][k] / cnt : 0
        }
    }

    if padBorder {
        var trimmed = [[Float]](repeating: [], count: 2)
        for c in 0..<2 { trimmed[c] = Array(result[c][BORDER..<(totalLen - BORDER)]) }
        return trimmed
    }
    return result
}

// MARK: - Main

func findSpecModel(near binary: URL) -> URL? {
    let candidates = [
        binary.deletingLastPathComponent().appendingPathComponent("model_spec.mlpackage"),
        binary.deletingLastPathComponent().appendingPathComponent("model_spec.mlmodelc"),
    ]
    for c in candidates where FileManager.default.fileExists(atPath: c.path) { return c }
    return nil
}

func main() throws {
    let args = CommandLine.arguments
    guard args.count >= 2 else { throw SpliffError.usage }

    let inputURL = URL(fileURLWithPath: args[1])
    guard FileManager.default.fileExists(atPath: inputURL.path) else {
        throw SpliffError.fileNotFound(inputURL.path)
    }
    let outDir: URL
    if args.count >= 3 {
        outDir = URL(fileURLWithPath: args[2], isDirectory: true)
    } else {
        outDir = URL(fileURLWithPath: "out", isDirectory: true)
            .appendingPathComponent(inputURL.deletingPathExtension().lastPathComponent, isDirectory: true)
    }
    try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

    let binaryURL = URL(fileURLWithPath: args[0]).standardizedFileURL
    guard let modelURL = findSpecModel(near: binaryURL) else {
        throw SpliffError.modelNotFound(binaryURL.deletingLastPathComponent().path)
    }

    FileHandle.standardError.write("Loading model: \(modelURL.lastPathComponent) (first-time ANE compile may take 30-60s)\n".data(using: .utf8)!)
    let tLoad = Date()
    let sep = try SpecSeparator(url: modelURL)
    let stft = try STFTProcessor(nFFT: N_FFT, hop: HOP_LENGTH, nFrames: N_FRAMES, chunkSize: CHUNK_SIZE)
    FileHandle.standardError.write("Model ready in \(String(format: "%.1f", -tLoad.timeIntervalSinceNow))s\n".data(using: .utf8)!)

    FileHandle.standardError.write("Reading audio: \(inputURL.lastPathComponent)\n".data(using: .utf8)!)
    let mix = try loadAudioStereo44k(url: inputURL)
    FileHandle.standardError.write("Loaded \(mix[0].count) frames (\(String(format: "%.1f", Double(mix[0].count) / SAMPLE_RATE))s)\n".data(using: .utf8)!)

    let mono = try demix(separator: sep, stft: stft, mix: mix)

    var stereo = [[Float]](repeating: [], count: 2)
    for c in 0..<2 {
        var arr = [Float](repeating: 0, count: mix[c].count)
        let n = min(mix[c].count, mono[c].count)
        for k in 0..<n { arr[k] = mix[c][k] - mono[c][k] }
        stereo[c] = arr
    }

    try writeWavStereo44k(url: outDir.appendingPathComponent("mono.wav"), audio: mono)
    try writeWavStereo44k(url: outDir.appendingPathComponent("stereo.wav"), audio: stereo)
    FileHandle.standardError.write("Wrote \(outDir.path)/mono.wav and stereo.wav\n".data(using: .utf8)!)
}

do { try main() } catch {
    FileHandle.standardError.write("error: \(error)\n".data(using: .utf8)!)
    exit(1)
}
