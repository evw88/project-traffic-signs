"use client";

import { useState, useRef, useEffect } from "react";

export default function Page() {
  const [mode, setMode] = useState("image"); // "image" | "video"

  // — image mode —
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);

  // — shared —
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [drag, setDrag] = useState(false);
  const [conf, setConf] = useState(0.30);
  const [imgsz, setImgSz] = useState(416);

  // — video (live) mode —
  const [videoName, setVideoName] = useState("");
  const [videoURL, setVideoURL] = useState(null);
  const [live, setLive] = useState(false);
  const [liveDets, setLiveDets] = useState([]);
  const [liveStats, setLiveStats] = useState({ frames: 0, signs: 0, classes: {} });
  const [vstats, setVStats] = useState({ playing: false, w: 0, h: 0, sent: 0, ok: 0, http: null });
  const [landmark, setLandmark] = useState(null); // best-frame landmark of the last second

  const inputRef = useRef(null);
  const videoRef = useRef(null);
  const overlayRef = useRef(null); // canvas drawn on top of the playing video
  const captureRef = useRef(null); // hidden canvas that grabs frames
  const busyRef = useRef(false);   // one frame request at a time
  const timerRef = useRef(null);
  const confRef = useRef(conf);
  confRef.current = conf;
  const imgszRef = useRef(imgsz);
  imgszRef.current = imgsz;
  const lastRef = useRef([]);   // hold the last detections to stop box flickering
  const missRef = useRef(0);    // consecutive empty frames
  const zeroRef = useRef(0);    // videoWidth===0 watchdog counter
  const secBufRef = useRef([]); // frames captured during the current second
  const flushRef = useRef(null); // 1 Hz timer that sends the second's buffer

  useEffect(() => () => { clearInterval(timerRef.current); clearInterval(flushRef.current); }, []);

  function resetLiveStats() {
    setLiveDets([]);
    setLiveStats({ frames: 0, signs: 0, classes: {} });
    setLandmark(null);
    lastRef.current = [];
    missRef.current = 0;
    zeroRef.current = 0;
    secBufRef.current = [];
    resetVStats();
  }

  function resetVStats() {
    setVStats({ playing: false, w: 0, h: 0, sent: 0, ok: 0, http: null });
  }

  function pick(f) {
    if (!f) return;
    if (f.type.startsWith("video/")) return pickVideo(f);
    if (!f.type.startsWith("image/")) return;
    stopLive();
    setError(null); setResult(null);
    if (preview) URL.revokeObjectURL(preview);
    if (videoURL) URL.revokeObjectURL(videoURL);
    setMode("image");
    setVideoName(""); setVideoURL(null);
    setFile(f);
    setPreview(URL.createObjectURL(f));
    resetLiveStats();
  }

  function pickVideo(f) {
    stopLive();
    setError(null); setResult(null);
    if (preview) URL.revokeObjectURL(preview);
    if (videoURL) URL.revokeObjectURL(videoURL);
    setMode("video");
    setFile(null); setPreview(null);
    setVideoName(f.name);
    setVideoURL(URL.createObjectURL(f));
    resetLiveStats();
  }

  function switchMode(m) {
    if (m === mode) return;
    stopLive();
    setError(null); setResult(null);
    if (preview) URL.revokeObjectURL(preview);
    if (videoURL) URL.revokeObjectURL(videoURL);
    setFile(null); setPreview(null); setVideoName(""); setVideoURL(null);
    resetLiveStats();
    setImgSz(m === "video" ? 960 : 416); // dashcam signs are small → scan harder
    setMode(m);
  }

  function clearAll() {
    stopLive();
    if (mode === "image") {
      if (preview) URL.revokeObjectURL(preview);
      setFile(null); setPreview(null);
    } else {
      if (videoURL) URL.revokeObjectURL(videoURL);
      setVideoName(""); setVideoURL(null);
    }
    setResult(null); setError(null);
    resetLiveStats();
  }

  async function analyze() {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const fd = new FormData();
      fd.append("image", file);
      const r = await fetch(`/api/infer?conf=${confRef.current}&imgsz=${imgszRef.current}`, { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || data.detail || `HTTP ${r.status}`);
      setResult(data);
    } catch (e) {
      setError(e.message + " — make sure the model server is running:  python server/infer_api.py");
    } finally {
      setLoading(false);
    }
  }

  // — video live loop -------------------------------------------------------
  // Frames are captured ~9/s into a per-second buffer. Once a second is
  // complete the whole buffer goes to POST /infer_second, which picks the
  // BEST-FRAME LANDMARK (sharpest / highest-contrast / newest frame) and
  // runs detection only on that winner — fewer, better detections.
  function stopLive() {
    clearInterval(timerRef.current);
    timerRef.current = null;
    clearInterval(flushRef.current);
    flushRef.current = null;
    busyRef.current = false;
    secBufRef.current = [];
    setLive(false);
  }

  function toggleLive() {
    if (live) return stopLive();
    const v = videoRef.current;
    if (!v || !videoURL) return;
    setError(null);
    resetVStats();
    if (v.paused || v.ended) v.play().catch(() => {});
    setLive(true);
    secBufRef.current = [];
    clearInterval(timerRef.current);
    timerRef.current = setInterval(grabFrame, 110); // ~9 frames buffered per second
    clearInterval(flushRef.current);
    flushRef.current = setInterval(flushSecond, 1000); // one landmark request per second
    grabFrame();
    setTimeout(flushSecond, 1000);
  }

  function grabFrame() {
    const v = videoRef.current, c = captureRef.current;
    if (!v || !c) return;
    if (v.paused || v.ended) { setVStats((s) => ({ ...s, playing: false })); return; }
    if (!v.videoWidth) {
      zeroRef.current += 1;                                  // video never decoded
      if (zeroRef.current > 20) {
        setError("The video never decoded (videoWidth = 0) — the browser can't play this file/codec. Convert it to mp4 H.264 (VLC/HandBrake) and try again.");
        stopLive();
      }
      return;
    }
    zeroRef.current = 0;
    // keep uploaded frames light: cap the long side at 1600 px (both axes)
    const scale = Math.min(1, 1600 / v.videoWidth, 1600 / v.videoHeight);
    const w = Math.round(v.videoWidth * scale) || v.videoWidth;
    const h = Math.round(v.videoHeight * scale) || v.videoHeight;
    c.width = w; c.height = h;
    c.getContext("2d", { alpha: false }).drawImage(v, 0, 0, w, h);
    c.toBlob((blob) => {
      if (!blob) return;
      secBufRef.current.push({ blob, t: v.currentTime });
      if (secBufRef.current.length > 12) secBufRef.current.shift(); // safety cap
      setVStats((s) => ({ ...s, playing: !v.paused, w: v.videoWidth, h: v.videoHeight }));
    }, "image/jpeg", 0.6);
  }

  function flushSecond() {
    const buf = secBufRef.current;
    if (!buf.length || busyRef.current) return;      // never overlap requests
    const frames = buf.splice(0, buf.length);        // consume the second
    busyRef.current = true;
    const fd = new FormData();
    frames.forEach((f, i) => fd.append("images", new File([f.blob], `f${i}.jpg`, { type: "image/jpeg" })));
    fetch(`/api/infer_second?conf=${confRef.current}&imgsz=${imgszRef.current}&top=1`, { method: "POST", body: fd })
      .then(async (r) => {
        const st = r.status;
        const data = await r.json().catch(() => ({}));
        const v = videoRef.current;
        setVStats((s) => ({
          ...s, playing: !!(v && !v.paused), w: v?.videoWidth || s.w, h: v?.videoHeight || s.h,
          http: st, sent: s.sent + 1, ok: s.ok + (st === 200 ? 1 : 0),
        }));
        if (data.error || data.detail) throw new Error(data.error || data.detail);
        const winner = data.results?.[0];
        if (!winner) return;
        const dets = winner.detections || [];
        setLandmark({
          score: winner.landmark_score ?? null,
          index: winner.landmark_index ?? 0,
          of: data.count,
          selected: data.selected,
        });
        if (dets.length) { lastRef.current = dets; missRef.current = 0; }
        else { missRef.current += 1; }
        const shown = dets.length ? dets
          : (missRef.current < 3 ? lastRef.current : []); // hold boxes briefly on miss
        setLiveDets(shown);
        setLiveStats((s) => {
          const classes = { ...s.classes };
          dets.forEach((d) => { classes[d.class_name] = (classes[d.class_name] || 0) + 1; });
          return { frames: s.frames + 1, signs: s.signs + dets.length, classes };
        });
        drawOverlay(winner.width, winner.height, shown);
      })
      .catch((e) => {
        setError(e.message + " — make sure the model server is running:  python server/infer_api.py");
        stopLive();
      })
      .finally(() => { busyRef.current = false; });
  }

  function drawOverlay(w, h, detections) {
    const cv = overlayRef.current;
    if (!cv) return;
    cv.width = w; cv.height = h;
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    ctx.lineJoin = "round";
    ctx.textBaseline = "top";
    const lw = Math.max(2, Math.round(w / 320));
    const font = Math.max(12, Math.round(w / 56));
    const pad = 3, th = font + pad * 2;
    ctx.font = `${font}px "Segoe UI", sans-serif`;
    for (const d of detections) {
      const [x1, y1, x2, y2] = d.box;
      ctx.lineWidth = lw;
      ctx.strokeStyle = "#ffc400";
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const l1 = `${d.class_name} ${Math.round(d.confidence * 100)}%`;
      const ly1 = Math.max(0, y1 - th - 2);
      ctx.fillStyle = "rgba(30, 20, 0, .78)";
      ctx.fillRect(x1, ly1, ctx.measureText(l1).width + pad * 2, th);
      ctx.fillStyle = "#ffd54a";
      ctx.fillText(l1, x1 + pad, ly1 + pad);
    }
  }

  function onDrop(e) {
    e.preventDefault();
    setDrag(false);
    pick(e.dataTransfer.files?.[0]);
  }

  return (
    <div className="page">
      <div className="hero">
        <h1>🚦 Traffic Sign Recognition</h1>
        <p>
          YOLO11s detector + ResNet18 classifier (v4) detect and classify traffic signs.<br />
          Upload a photo — or drop dashcam footage and watch live best-frame detection.
        </p>
      </div>

      <div className="modebar">
        <button className={`modebtn ${mode === "image" ? "on" : ""}`} onClick={() => switchMode("image")}>🖼 Photo</button>
        <button className={`modebtn ${mode === "video" ? "on" : ""}`} onClick={() => switchMode("video")}>🎥 Dashcam video</button>
      </div>

      <div
        className={`card ${drag ? "dropzone drag" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={onDrop}
      >
        {mode === "image" ? (
          <>
            <div className="dropzone" onClick={() => inputRef.current?.click()}>
              <p style={{ margin: 0 }}>
                {file ? <>Selected: <strong>{file.name}</strong></> : <>Drag &amp; drop an image here, or <strong>browse</strong></>}
              </p>
              {preview && <img className="preview" src={preview} alt="selected" />}
            </div>
            <div className="row">
              <button className="btn" disabled={!file || loading} onClick={analyze}>
                {loading ? "Analyzing…" : "🔍 Detect signs"}
              </button>
              {file && (
                <button className="btn" style={{ background: "#22304d" }} disabled={loading} onClick={clearAll}>
                  Clear
                </button>
              )}
            </div>
          </>
        ) : (
          <>
            <div className="dropzone" onClick={() => inputRef.current?.click()}>
              <p style={{ margin: 0 }}>
                {videoName
                  ? <>Selected: <strong>{videoName}</strong> — press ▶ start for live detection</>
                  : <>Drag &amp; drop a dashcam video (mp4/avi/webm), or <strong>browse</strong></>}
              </p>
            </div>
            {videoURL && (
              <div className="video-wrap">
                <video
                  ref={videoRef}
                  src={videoURL}
                  controls
                  muted
                  playsInline
                  onEnded={stopLive}
                  onError={() => {
                    stopLive();
                    setError("The browser can't play this video file (unsupported codec) — convert to mp4/H.264 (VLC or HandBrake) and try again.");
                  }}
                />
                <canvas ref={overlayRef} />
                <canvas ref={captureRef} hidden /> {/* frame grabber — non-visual on purpose */}
              </div>
            )}
          </>
        )}

        <input
          ref={inputRef}
          type="file"
          accept={mode === "image" ? "image/*" : "video/*"}
          hidden
          onChange={(e) => pick(e.target.files?.[0])}
        />
      </div>

      <div className="confrow">
        <label htmlFor="conf">Detection confidence</label>
        <input
          id="conf"
          type="range"
          min="0.10"
          max="0.90"
          step="0.05"
          value={conf}
          onChange={(e) => setConf(parseFloat(e.target.value))}
        />
        <strong>{conf.toFixed(2)}</strong>
      </div>

      <div className="confrow">
        <span>Sign scale in frame</span>
        {[416, 640, 960, 1280].map((s) => (
          <button key={s} className={`sizebtn ${imgsz === s ? "on" : ""}`} onClick={() => setImgSz(s)}>
            {s}
          </button>
        ))}
        <span className="hint">{mode === "video" ? "small/far signs → higher" : "close-up signs → 416"}</span>
      </div>

      {mode === "video" && videoURL && (
        <div className="row">
          <button className="btn" onClick={toggleLive}>
            {live ? "⏹ Stop live detection" : "▶ Start live detection"}
          </button>
          <button className="btn" style={{ background: "#22304d" }} onClick={clearAll}>
            Clear
          </button>
        </div>
      )}

      {mode === "video" && videoURL && (
        <div className="card" style={{ marginTop: 20 }}>
          <div className="livehead">
            {live && <span className="dot" />}
            {live ? "Live detection running" : "Live detection idle — press ▶ start"}
          </div>
          <p style={{ color: "var(--muted)", fontSize: 12.5, margin: "8px 0 0" }}>
            {vstats.playing ? "▶ playing" : "⏸ not playing"}
            {vstats.w ? ` ${vstats.w}×${vstats.h}` : " (no frames decoded)"}
            {" · "}requests sent <strong style={{ color: "var(--text)" }}>{vstats.sent}</strong>
            {vstats.http != null && <>{" · "}last HTTP <strong style={{ color: "var(--text)" }}>{vstats.http}</strong></>}
            {!live && !vstats.sent && <> — start the video and press ▶ start</>}
          </p>
          {landmark && (
            <p style={{ color: "var(--muted)", fontSize: 12.5, margin: "4px 0 0" }}>
              ⭐ best-frame landmark: frame <strong style={{ color: "var(--text)" }}>{landmark.index + 1}</strong>
              {" / "}{landmark.of}
              {landmark.score != null && <> · quality <strong style={{ color: "var(--text)" }}>{Math.round(landmark.score * 100)}%</strong></>}
              {" · "}1 of {landmark.of} frames analysed per second
            </p>
          )}
          {liveStats.signs > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10 }}>
              <span className="chip orange">🎞 frames {liveStats.frames}</span>
              <span className="chip orange">signs {liveStats.signs}</span>
              {Object.entries(liveStats.classes).map(([cls, n]) => (
                <span key={cls} className="chip">{cls} × {n}</span>
              ))}
            </div>
          )}
          {liveDets.length === 0 ? (
            <p style={{ textAlign: "center", color: "var(--muted)", margin: "10px 0 0" }}>
              {live ? "No sign on the current frame…" : "Detections appear here while the video plays."}
            </p>
          ) : (
            <div className="dets" style={{ marginTop: 10 }}>
              {liveDets.map((d, i) => (
                <div className="det" key={i}>
                  <span className="chip">{d.class_name}</span>
                  <span className="bar">{Math.round(d.confidence * 100)}%</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {loading && (
        <div className="card" style={{ marginTop: 20, textAlign: "center" }}>
          <div className="spinner" />
          Running model…
        </div>
      )}

      {error && (
        <div className="card" style={{ marginTop: 20 }}>
          <div className="error">{error}</div>
        </div>
      )}

      {result && mode === "image" && (
        <div className="card result" style={{ marginTop: 20 }}>
          {result.detections.length === 0
            ? <p style={{ textAlign: "center", color: "var(--muted)" }}>No traffic sign detected — try an image with signs closer to the camera.</p>
            : <p style={{ margin: 0, color: "var(--muted)" }}>{result.detections.length} sign(s) detected.</p>}
          <img src={result.annotated} alt="annotated result" />
          <div className="dets">
            {result.detections.map((d, i) => (
              <div className="det" key={i}>
                <span className="chip">{d.class_name}</span>
                <span className="bar">{Math.round(d.confidence * 100)}%</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <p className="tip">
        API service: <code>python server/infer_api.py</code> before using the UI.<br />
        Endpoints — POST <code>/infer</code> (image) · POST <code>/infer_second</code> (best-frame landmark) · POST <code>/infer_batch</code> (several frames) · GET <code>/health</code><br />
        Video mode buffers ~9 frames per second, picks the <strong>best-frame landmark</strong> (sharpest + highest contrast + freshest motion) and detects on it once per second.<br />
        Small/far signs barely visible at 416 px — raise <em>Sign scale</em> (imgsz) and lower confidence.
      </p>
    </div>
  );
}
